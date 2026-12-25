"""Data loading and preprocessing for the diabetes dataset."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

class DataPreprocessor:
    def __init__(self, config: dict[str, Any], logger: Any): #loads the configuratn and logger data, we keep the data in constrctor that will be used thru out the class
        self.config = config
        self.logger = logger
        self.scaler: StandardScaler | None = None
        self.imputation_values: dict[str, float] | None = None
        self.feature_columns: list[str] | None = None
        self.split_manifest: dict[str, Any] | None = None
        self.target_column: str | None = config["data"].get("target_column") #(bitwise OR = | ) it holds the instance 
        raw_zero_cols = config["preprocessing"].get("zero_as_missing_columns")
        if raw_zero_cols is None:
            self.zero_as_missing_columns: tuple[str, ...] = ("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")
        else:
            self.zero_as_missing_columns = tuple(raw_zero_cols)

    def resolve_target_column(self, df: pd.DataFrame) -> str: #it determines the target column from the dataset
        if self.target_column:
            return self.target_column
        if "Outcome" in df.columns: #target column from diabetes.csv
            return "Outcome"
        if "Diabetes_binary" in df.columns: #target column in diabetes binary csv 
            return "Diabetes_binary"
        raise ValueError("Could not determine target column. Set 'data.target_column' in the config.")

    def load_data(self, file_path: str) -> pd.DataFrame: #loaded the data into the model
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Data file not found: {path}")
        df = pd.read_csv(path)
        self.target_column = self.resolve_target_column(df)
        # Keep only configured zero-as-missing columns present in this dataset.
        self.zero_as_missing_columns = tuple(c for c in self.zero_as_missing_columns if c in df.columns)

        required = {self.target_column}
        if self.config["preprocessing"].get("required_features"):
            required |= set(self.config["preprocessing"]["required_features"])
        elif self.target_column == "Outcome":
            required |= set(self.zero_as_missing_columns) | {"Pregnancies", "DiabetesPedigreeFunction", "Age"}

        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
        self.logger.info("Loaded data with shape %s", df.shape)
        return df.copy()

    def handle_missing_values(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Impute predictors with medians fitted on the training partition only."""
        result = df.copy()
        for column in self.zero_as_missing_columns:
            if column in result.columns:
                result[column] = result[column].replace(0, np.nan)
        if self.target_column in result and result[self.target_column].isna().any():
            raise ValueError(f"Target column {self.target_column!r} contains missing values")
        columns = [column for column in result.columns if column != self.target_column]
        if fit:
            self.imputation_values = {column: float(result[column].median()) for column in columns}
        elif self.imputation_values is None:
            raise ValueError("Imputation values are not fitted; call handle_missing_values(..., fit=True) first")
        for column in columns:
            if result[column].isna().any():
                median = (self.imputation_values or {}).get(column)
                if median is None or pd.isna(median):
                    raise ValueError(f"Cannot impute {column!r}: no training median is available")
                result[column] = result[column].fillna(median)
        self.logger.info("Applied training-fitted median imputation")
        return result

    def apply_feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame: #creates derieved features
        if not self.config["preprocessing"].get("feature_engineering", False):
            return df

        result = df.copy()
        if "BMI" in result.columns:
            result["BMI_category"] = pd.cut(
                result["BMI"],
                bins=[-np.inf, 18.5, 24.9, 29.9, np.inf], #creates categorial intervals for BMI from -infinite to +infinite
                labels=[0, 1, 2, 3],#it basically is a frame for those intervals
            ).astype(int)
        if "Age" in result.columns:
            age_encoding = self.config["preprocessing"].get("age_encoding", "auto")
            is_brfss_age_code = age_encoding == "brfss_code" or (
                age_encoding == "auto"
                and {"HighBP", "HighChol", "GenHlth"}.issubset(result.columns)
                and result["Age"].dropna().between(1, 13).all()
            )
            if is_brfss_age_code:
                # BRFSS2015 Age codes: 1-2 (<30), 3-6 (30-49), 7-9 (50-64), 10-13 (65+)
                age_bins = [-np.inf, 2, 6, 9, np.inf]
            else:
                age_bins = [-np.inf, 30, 50, 65, np.inf]
            result["Age_group"] = pd.cut(
                result["Age"],
                bins=age_bins,
                labels=[0, 1, 2, 3],
            ).astype(int)
        if set(["HighBP", "HighChol", "HeartDiseaseorAttack", "Stroke"]).issubset(result.columns): #we are checking if the columns are existing in the dataset if not exists then we are creating new columns
            result["metabolic_risk"] = (
                result[["HighBP", "HighChol", "HeartDiseaseorAttack", "Stroke"]].sum(axis=1)
            )
        if set(["Smoker", "HvyAlcoholConsump", "DiffWalk"]).issubset(result.columns):
            result["lifestyle_risk"] = (
                result[["Smoker", "HvyAlcoholConsump", "DiffWalk"]].sum(axis=1)
            )
        if set(["PhysActivity", "Fruits", "Veggies"]).issubset(result.columns):
            result["healthy_habits"] = (
                result[["PhysActivity", "Fruits", "Veggies"]].sum(axis=1)
            )
        if set(["Age", "BMI"]).issubset(result.columns):
            result["age_bmi_interaction"] = result["Age"] * result["BMI"]

        self.logger.info("Applied feature engineering and created derived features")
        return result

    def rebalance_data(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]: #handles class imbalance
        strategy = self.config["data"].get("rebalance_strategy")
        if strategy != "oversample_minority": #minority class = ek column me agar 1 and 0 he and 1 kam he then wo minority he
            return X, y #oversampling = duplicate data generation/ data augmentation because SMOTE and ADASYN is 

        target_ratio = float(self.config["data"].get("oversample_target_ratio", 1.0))
        if target_ratio <= 0:
            return X, y

        unique, counts = np.unique(y, return_counts=True)
        if len(unique) < 2:
            return X, y

        majority_class = unique[np.argmax(counts)]
        minority_class = unique[np.argmin(counts)]
        majority_count = int(counts.max())
        minority_count = int(counts.min())
        desired_minority = int(np.ceil(majority_count * target_ratio))

        if minority_count >= desired_minority:
            self.logger.info(
                "Minority class already meets target ratio (%s). No oversampling applied.",
                target_ratio,
            )
            return X, y

        minority_indices = np.where(y == minority_class)[0]
        rng = np.random.default_rng(self.config["data"]["random_state"])
        additional_indices = rng.choice(minority_indices, desired_minority - minority_count, replace=True)
        X_resampled = np.vstack([X, X[additional_indices]])
        y_resampled = np.hstack([y, y[additional_indices]])
        self.logger.info(
            "Oversampled minority class from %d to %d samples to achieve ratio %.2f",
            minority_count,
            desired_minority,
            target_ratio,
        )
        return X_resampled, y_resampled

    def detect_outliers(self, df: pd.DataFrame, method: str = "iqr") -> pd.DataFrame:
        if method not in {"iqr", "zscore"}:
            raise ValueError("method must be 'iqr' or 'zscore'")
        numeric_columns = [column for column in df.select_dtypes(include=np.number).columns if column != self.target_column]
        counts: dict[str, int] = {}
        for column in numeric_columns:
            series = df[column]
            if method == "iqr": #iqr is the method for setting threshhold
                q1, q3 = series.quantile([0.25, 0.75])
                iqr = q3 - q1 #inter quartile method
                mask = (series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)
            else:
                std = series.std()
                mask = pd.Series(False, index=df.index) if std == 0 else ((series - series.mean()).abs() / std > 3)
            counts[column] = int(mask.sum())
        self.logger.info("Detected outliers (%s): %s", method, counts)
        return df.copy()

    def scale_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame: # the larger values are rescaled in a arange of 0 to 1
        result = df.copy() #feature scaling is for numeric column except the target column
        if not self.config["preprocessing"]["scale_features"]:
            return result
        columns = [column for column in result.select_dtypes(include=np.number).columns if column != self.target_column]
        if fit:
            self.scaler = StandardScaler().fit(result[columns].to_numpy())
        if self.scaler is None:
            raise ValueError("Scaler is not fitted; call scale_features(..., fit=True) first")
        result[columns] = self.scaler.transform(result[columns].to_numpy())
        return result
        #fit = detects the underlying patterns and structure of dataset and then trains
        #fit-transform = detects the patterns and also trains them accordingly
    def split_data(self, df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42): #random state determine the ideal split for training and testing data for running model
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        n_splits = max(2, round(1 / test_size))
        train_indices, test_indices = self._stratified_group_split(
            df, np.arange(len(df)), n_splits, random_state
        )
        return df.iloc[train_indices].copy(), df.iloc[test_indices].copy()

    def _group_ids(self, df: pd.DataFrame) -> np.ndarray:
        """Keep identical predictor rows together, regardless of their target labels."""
        return pd.MultiIndex.from_frame(df.drop(columns=[self.target_column])).factorize(sort=False)[0]

    def _stratified_group_split(
        self, df: pd.DataFrame, indices: np.ndarray, n_splits: int, random_state: int
    ) -> tuple[np.ndarray, np.ndarray]:
        subset = df.iloc[indices]
        groups = self._group_ids(df)[indices]
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        first, second = next(splitter.split(np.zeros(len(subset)), subset[self.target_column], groups))
        return indices[first], indices[second]

    def split_train_validation_test(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Create deterministic, approximately 60/20/20 grouped, stratified partitions."""
        seed = int(self.config["data"]["random_state"])
        fractions = self.config["data"].get(
            "split_fractions", {"train": 0.6, "validation": 0.2, "test": 0.2}
        )
        if set(fractions) != {"train", "validation", "test"} or not np.isclose(sum(fractions.values()), 1):
            raise ValueError("split_fractions must define train, validation, and test values summing to 1")
        if any(value <= 0 or value >= 1 for value in fractions.values()):
            raise ValueError("Every split fraction must be between 0 and 1")
        test_folds = max(2, round(1 / fractions["test"]))
        validation_folds = max(2, round((1 - fractions["test"]) / fractions["validation"]))
        train_validation_indices, test_indices = self._stratified_group_split(
            df, np.arange(len(df)), n_splits=test_folds, random_state=seed
        )
        train_indices, validation_indices = self._stratified_group_split(
            df, train_validation_indices, n_splits=validation_folds, random_state=seed + 1
        )
        all_groups = self._group_ids(df)
        partitions = {
            "train": df.iloc[train_indices].copy(),
            "validation": df.iloc[validation_indices].copy(),
            "test": df.iloc[test_indices].copy(),
        }
        group_sets = {
            "train": set(all_groups[train_indices]),
            "validation": set(all_groups[validation_indices]),
            "test": set(all_groups[test_indices]),
        }
        cross_partition_overlaps = {}
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
            overlap_count = len(group_sets[left].intersection(group_sets[right]))
            cross_partition_overlaps[f"{left}_{right}"] = overlap_count
            if overlap_count:
                raise RuntimeError(f"Duplicate predictor groups cross {left}/{right}: {overlap_count}")

        group_labels = pd.DataFrame({"group": all_groups, "target": df[self.target_column].to_numpy()})
        self.split_manifest = {
            "dataset_path": str(self.config["data"]["raw_path"]),
            "dataset_sha256": hashlib.sha256(Path(self.config["data"]["raw_path"]).read_bytes()).hexdigest(),
            "target_column": self.target_column,
            "random_seed": seed,
            "split_seeds": {"test_holdout": seed, "validation_holdout": seed + 1},
            "split_method": f"StratifiedGroupKFold ({test_folds} folds, then {validation_folds} folds)",
            "group_definition": "Exact predictor-row equality excluding target; conflicting labels remain grouped",
            "requested_fractions": fractions,
            "partitions": {
                name: {
                    "rows": len(partition),
                    "fraction": len(partition) / len(df),
                    "class_counts": {
                        str(k): int(v)
                        for k, v in partition[self.target_column].value_counts().sort_index().items()
                    },
                }
                for name, partition in partitions.items()
            },
            "unique_predictor_groups": int(pd.Series(all_groups).nunique()),
            "duplicate_predictor_rows": int(pd.Series(all_groups).duplicated().sum()),
            "predictor_groups_with_conflicting_labels": int(group_labels.groupby("group")["target"].nunique().gt(1).sum()),
            "cross_partition_duplicate_groups": cross_partition_overlaps,
            "scikit_learn_version": sklearn.__version__,
        }
        return partitions["train"], partitions["validation"], partitions["test"]

    def preprocess(self, input_path: str, output_path: str | None = None): #calls all the above function that has been carried out above
        df = self.load_data(input_path)
        train_df, validation_df, test_df = self.split_train_validation_test(df)
        if self.config["preprocessing"]["handle_missing"]:
            train_df = self.handle_missing_values(train_df, fit=True)
            validation_df = self.handle_missing_values(validation_df, fit=False)
            test_df = self.handle_missing_values(test_df, fit=False)
        if self.config["preprocessing"]["detect_outliers"]:
            self.detect_outliers(train_df, self.config["preprocessing"]["outlier_method"])
        train_df = self.apply_feature_engineering(train_df)
        validation_df = self.apply_feature_engineering(validation_df)
        test_df = self.apply_feature_engineering(test_df)
        self.feature_columns = [column for column in train_df.columns if column != self.target_column]
        train_df = self.scale_features(train_df, fit=True)
        validation_df = self.scale_features(validation_df, fit=False)
        test_df = self.scale_features(test_df, fit=False)
        if output_path:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            train_df.to_csv(path, index=False)
        if self.split_manifest:
            manifest_path = Path(self.config["data"].get("split_manifest_path", "results/split_manifest.json"))
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(json.dumps(self.split_manifest, indent=2) + "\n")
        return (
            train_df[self.feature_columns].to_numpy(), validation_df[self.feature_columns].to_numpy(),
            test_df[self.feature_columns].to_numpy(), train_df[self.target_column].to_numpy(),
            validation_df[self.target_column].to_numpy(), test_df[self.target_column].to_numpy(),
            train_df, validation_df, test_df,
        )

    def get_feature_names(self) -> list[str]: #if no feature is present in the dataset then it raises the error as shown
        if self.feature_columns is None:
            raise ValueError("Data has not been preprocessed yet")
        return self.feature_columns.copy()
