"""Continuous Gaussian DDPM for tabular health indicators.

Note:
    This module implements a continuous Gaussian Denoising Diffusion
    Probabilistic Model (DDPM) over dense numeric feature vectors with
    sinusoidal timestep embeddings. It is **not** canonical mixed-type TabDDPM
    (which combines Gaussian diffusion for continuous features with multinomial
    diffusion for categorical features). When applied to binary/ordinal tabular
    datasets such as BRFSS2015, generated samples require explicit domain
    projection (thresholding/rounding/clipping) and fidelity validation.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm


class SinusoidalTimestepEmbedding(nn.Module):
    """Standard Transformer/DDPM sinusoidal positional embedding for timesteps."""

    def __init__(self, embed_dim: int):
        super().__init__()
        if embed_dim < 2:
            raise ValueError("embed_dim must be at least 2")
        self.embed_dim = embed_dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.float()
        half_dim = self.embed_dim // 2
        denom = max(1, half_dim - 1)
        freq = torch.exp(
            -math.log(10000.0) * torch.arange(half_dim, device=t.device, dtype=torch.float32) / denom
        )
        args = t.unsqueeze(1) * freq.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.embed_dim % 2 == 1:
            emb = nn.functional.pad(emb, (0, 1))
        return emb


class TabularDiffusionModel(nn.Module):
    """Noise-prediction MLP with sinusoidal timestep conditioning."""

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, time_embed_dim: Optional[int] = None):
        super().__init__()
        self.time_embed_dim = time_embed_dim or max(16, hidden_dim // 2)
        self.time_embedding = SinusoidalTimestepEmbedding(self.time_embed_dim)
        self.time_proj = nn.Sequential(
            nn.Linear(self.time_embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
        )
        layers = []
        for _ in range(max(1, num_layers)):
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.SiLU())
        self.blocks = nn.Sequential(*layers)
        self.output_proj = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_proj(self.time_embedding(t))
        h = self.input_proj(x) + t_emb
        h = h + self.blocks(h)
        return self.output_proj(h)


class TabularDiffusion:
    """Continuous Gaussian DDPM trainer and sampler for standardized tabular data."""

    def __init__(self, config: dict, logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.target_column = self.config["data"].get("target_column", "Outcome")
        diff_cfg = config["diffusion"]
        self.device = torch.device(diff_cfg["device"])
        self.num_timesteps = int(diff_cfg["num_timesteps"])
        self.beta_start = float(diff_cfg["beta_start"])
        self.beta_end = float(diff_cfg["beta_end"])
        self.beta_schedule = diff_cfg.get("beta_schedule", "linear")

        self.hidden_dim = int(diff_cfg["hidden_dim"])
        self.num_layers = int(diff_cfg["num_layers"])

        self.batch_size = int(diff_cfg["batch_size"])
        self.learning_rate = float(diff_cfg["learning_rate"])
        self.epochs = int(diff_cfg["epochs"])
        self.grad_clip_norm = float(diff_cfg.get("grad_clip_norm", 1.0))

        self.betas = self._get_beta_schedule().to(self.device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat(
            [torch.ones(1, device=self.device), self.alphas_cumprod[:-1]], dim=0
        )
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / torch.clamp(1.0 - self.alphas_cumprod, min=1e-8)
        )

        self.model: Optional[TabularDiffusionModel] = None
        self.feature_names: Optional[list[str]] = None
        self.training_loss_history: list[float] = []

    def _get_beta_schedule(self) -> torch.Tensor:
        if self.beta_schedule == "linear":
            return torch.linspace(self.beta_start, self.beta_end, self.num_timesteps, dtype=torch.float32)
        if self.beta_schedule == "cosine":
            steps = self.num_timesteps + 1
            s = 0.008
            x = torch.linspace(0, self.num_timesteps, steps, dtype=torch.float32)
            alphas_cumprod = torch.cos(((x / self.num_timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            return torch.clamp(betas, min=1e-5, max=0.999)
        raise ValueError(f"Unsupported beta_schedule: {self.beta_schedule!r}. Use 'linear' or 'cosine'.")

    def _q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alphas_cumprod_t = torch.sqrt(self.alphas_cumprod[t]).view(-1, 1)
        sqrt_one_minus_alphas_cumprod_t = torch.sqrt(1.0 - self.alphas_cumprod[t]).view(-1, 1)
        noisy_x = sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
        return noisy_x, noise

    def _p_losses(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)
        x_noisy, noise = self._q_sample(x_start, t, noise)
        predicted_noise = self.model(x_noisy, t)
        return nn.functional.mse_loss(predicted_noise, noise)

    def _p_sample(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            predicted_noise = self.model(x, t)
            alpha_t = self.alphas[t].view(-1, 1)
            alpha_cumprod_t = self.alphas_cumprod[t].view(-1, 1)
            beta_t = self.betas[t].view(-1, 1)
            posterior_var_t = self.posterior_variance[t].view(-1, 1)

            mean = (1.0 / torch.sqrt(alpha_t)) * (
                x - (beta_t / torch.sqrt(torch.clamp(1.0 - alpha_cumprod_t, min=1e-8))) * predicted_noise
            )
            nonzero_mask = (t > 0).float().view(-1, 1)
            noise = torch.randn_like(x)
            return mean + nonzero_mask * torch.sqrt(torch.clamp(posterior_var_t, min=1e-8)) * noise

    def train(self, data: np.ndarray, feature_names: list) -> None:
        self.logger.info(
            "Starting continuous Gaussian DDPM training (%s schedule, %d epochs, batch_size=%d)",
            self.beta_schedule,
            self.epochs,
            self.batch_size,
        )
        if len(data) == 0:
            raise ValueError("Cannot train diffusion model on empty data")
        self.feature_names = list(feature_names)
        data_tensor = torch.as_tensor(data, dtype=torch.float32, device=self.device)
        n_samples, input_dim = data_tensor.shape

        self.model = TabularDiffusionModel(input_dim, self.hidden_dim, self.num_layers).to(self.device)
        optimizer = optim.AdamW(self.model.parameters(), lr=self.learning_rate)
        self.training_loss_history = []
        self.model.train()

        effective_batch_size = min(self.batch_size, n_samples)
        for epoch in range(self.epochs):
            # True shuffled pass over the training data without replacement.
            perm = torch.randperm(n_samples, device=self.device)
            epoch_loss = 0.0
            seen = 0
            for start in range(0, n_samples, effective_batch_size):
                batch_idx = perm[start : start + effective_batch_size]
                batch = data_tensor[batch_idx]
                t = torch.randint(0, self.num_timesteps, (len(batch),), device=self.device)
                loss = self._p_losses(batch, t)

                optimizer.zero_grad()
                loss.backward()
                if self.grad_clip_norm > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                optimizer.step()

                epoch_loss += loss.item() * len(batch)
                seen += len(batch)

            avg_loss = epoch_loss / max(1, seen)
            self.training_loss_history.append(avg_loss)
            if (epoch + 1) % 10 == 0 or epoch == 0 or epoch + 1 == self.epochs:
                self.logger.info("Epoch %d/%d, Loss: %.4f", epoch + 1, self.epochs, avg_loss)
        self.logger.info("Continuous Gaussian DDPM training completed (final loss=%.4f)", self.training_loss_history[-1])

    def generate(self, num_samples: int, class_label: Optional[int] = None) -> pd.DataFrame:
        self.logger.info("Generating %d synthetic samples", num_samples)
        if self.model is None or self.feature_names is None:
            raise ValueError("Model not trained. Call train() first.")

        self.model.eval()
        x = torch.randn(num_samples, len(self.feature_names), device=self.device)
        with torch.no_grad():
            for t in tqdm(range(self.num_timesteps - 1, -1, -1), desc="Generating samples"):
                t_tensor = torch.full((num_samples,), t, dtype=torch.long, device=self.device)
                x = self._p_sample(x, t_tensor)
        synthetic_data = x.cpu().numpy()

        df = pd.DataFrame(synthetic_data, columns=self.feature_names)
        if class_label is not None:
            df[self.target_column] = class_label
        self.logger.info("Generated %d synthetic samples", num_samples)
        return df

    def generate_balanced(self, num_samples_per_class: int) -> pd.DataFrame:
        self.logger.info("Generating %d samples per class", num_samples_per_class)
        df_class_0 = self.generate(num_samples_per_class, class_label=0)
        df_class_1 = self.generate(num_samples_per_class, class_label=1)
        df_balanced = pd.concat([df_class_0, df_class_1], ignore_index=True)
        self.logger.info("Generated %d total samples", len(df_balanced))
        return df_balanced

    def save_synthetic_data(self, df: pd.DataFrame, save_path: str) -> None:
        save_file = Path(save_path)
        save_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
        self.logger.info("Saved synthetic data to %s", save_path)
