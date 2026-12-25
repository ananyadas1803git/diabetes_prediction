"""Exploratory plots for the training split."""
# Data Ananlysis happens thru out the model and EDA happens at begining of model building phase.
from pathlib import Path
from typing import Any

import matplotlib

# The pipeline runs without a display server (for example in CI or from a terminal).
matplotlib.use("Agg")#sets matplotlib to backend and it is saved and stored in results folder , it does not require any frontend display
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


class EDAAnalyzer:
    def __init__(self, config: dict[str, Any], logger: Any):
        self.logger = logger #logger contains data collected thru out the functioning of the model pipeline(model ka jo functioning hota rehta he wo logger me store hote jaata he)
        self.target_column = config["data"].get("target_column", "Outcome")
        self.random_state = config["data"].get("random_state", 42)
        self.plots_path = Path(config["evaluation"].get("plots_path", "results"))
        self.plots_path.mkdir(parents=True, exist_ok=True)
# Creating functions for every plot generations thru out the model
    def _save(self, name: str): #tight layout function - fixes the graph generation of the plot within certain limits
        plt.tight_layout(); plt.savefig(self.plots_path / name, dpi=150, bbox_inches="tight"); plt.close() #saves the graph in results folder

    def correlation_heatmap(self, df):
        plt.figure(figsize=(10, 8)); sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", center=0); self._save("correlation_heatmap.png")

    def class_distribution(self, df):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5)); counts = df[self.target_column].value_counts().sort_index()
        sns.countplot(data=df, x=self.target_column, ax=axes[0]); axes[0].set_title("Class distribution")
        axes[1].pie(counts, labels=["Non-diabetic", "Diabetic"], autopct="%1.1f%%"); self._save("class_distribution.png")

    def histogram(self, df): #numeric is for selecting numeric columns for eda
        numeric = [c for c in df.select_dtypes("number") if c != self.target_column]; df[numeric].hist(figsize=(15, 10), bins=25); self._save("histograms.png")

    def pairplot(self, df):
        columns = [c for c in df.select_dtypes("number") if c != self.target_column][:5] + [self.target_column]# save.fig is goinf into results folder
        grid = sns.pairplot(df.sample(min(len(df), 500), random_state=self.random_state)[columns], hue=self.target_column); grid.savefig(self.plots_path / "pairplot.png", dpi=150); plt.close("all")

    def generate_missing_value_analysis(self, df): #bar graph for missing values
        missing = df.isna().sum(); plt.figure(figsize=(10, 5)); missing.plot.bar(); plt.ylabel("Missing values"); self._save("missing_values.png")

    def boxplot(self, df): #numeric columns
        numeric = [c for c in df.select_dtypes("number") if c != self.target_column]; df[numeric].plot.box(figsize=(15, 7), rot=45); self._save("boxplot.png")

    def statistical_summary(self, df): #avg, mode, median
        summary = df.describe(); summary.to_csv(self.plots_path / "statistical_summary.csv"); return summary

    def run_full_eda(self, df):
        #calls the statistical summary function for all the functions above by calling it inside run_full_eda (self.statistical_summary(df))
        for function in (self.correlation_heatmap, self.class_distribution, self.histogram, self.pairplot, self.generate_missing_value_analysis, self.boxplot): function(df)
        self.statistical_summary(df)


EdaAnalyser = EDAAnalyzer
