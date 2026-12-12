import json
import os
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


class TelcoDataPreprocessor:
    def __init__(self):
        self.numeric_features = ["tenure", "MonthlyCharges", "TotalCharges"]
        self.categorical_features = [
            "gender",
            "SeniorCitizen",
            "Partner",
            "Dependents",
            "PhoneService",
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
            "Contract",
            "PaperlessBilling",
            "PaymentMethod",
        ]
        self.scaler_means: Dict[str, float] = {}
        self.scaler_stds: Dict[str, float] = {}
        self.total_charges_median: float = 0.0
        self.feature_names_: List[str] = []
        self.one_hot_columns_: List[str] = []
        self.categorical_dummies_template: Optional[pd.DataFrame] = None
        self.is_fitted: bool = False

    def clean_raw_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()
        if "customerID" in data.columns:
            data = data.drop(columns=["customerID"])
            
        if "TotalCharges" in data.columns:
            data["TotalCharges"] = pd.to_numeric(data["TotalCharges"].astype(str).str.strip(), errors="coerce")
            data.loc[data["tenure"] == 0, "TotalCharges"] = 0.0
            
            if not self.is_fitted:
                valid_charges = data["TotalCharges"].dropna()
                self.total_charges_median = float(valid_charges.median()) if not valid_charges.empty else 0.0
                
            data["TotalCharges"] = data["TotalCharges"].fillna(self.total_charges_median)
            
        if "SeniorCitizen" in data.columns:
            data["SeniorCitizen"] = data["SeniorCitizen"].astype(str)
            
        return data

    def fit(self, df: pd.DataFrame, target_col: str = "Churn") -> "TelcoDataPreprocessor":
        cleaned = self.clean_raw_dataframe(df)
        
        for col in self.numeric_features:
            if col in cleaned.columns:
                mean_val = float(cleaned[col].mean())
                std_val = float(cleaned[col].std(ddof=0))
                self.scaler_means[col] = mean_val
                self.scaler_stds[col] = std_val if std_val > 1e-8 else 1.0

        cat_df = cleaned[[col for col in self.categorical_features if col in cleaned.columns]]
        dummies = pd.get_dummies(cat_df, drop_first=True, dtype=float)
        self.one_hot_columns_ = list(dummies.columns)
        self.categorical_dummies_template = dummies.iloc[:0].copy()

        self.feature_names_ = [f for f in self.numeric_features if f in cleaned.columns] + self.one_hot_columns_
        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame, target_col: str = "Churn") -> Tuple[np.ndarray, Optional[np.ndarray]]:
        cleaned = self.clean_raw_dataframe(df)

        y = None
        if target_col in cleaned.columns:
            target_series = cleaned[target_col].astype(str).str.strip().str.lower()
            y = target_series.map({"yes": 1, "1": 1, "no": 0, "0": 0}).values.astype(int)

        scaled_numerics = np.zeros((len(cleaned), len(self.numeric_features)), dtype=np.float64)
        for idx, col in enumerate(self.numeric_features):
            if col in cleaned.columns:
                mean_val = self.scaler_means.get(col, 0.0)
                std_val = self.scaler_stds.get(col, 1.0)
                scaled_numerics[:, idx] = (cleaned[col].values - mean_val) / std_val

        cat_df = cleaned[[col for col in self.categorical_features if col in cleaned.columns]]
        dummies = pd.get_dummies(cat_df, drop_first=False, dtype=float)

        if self.categorical_dummies_template is not None:
            full_dummies = pd.concat([self.categorical_dummies_template, dummies], axis=0).fillna(0.0)
            dummies_aligned = full_dummies.reindex(columns=self.one_hot_columns_, fill_value=0.0).iloc[len(self.categorical_dummies_template):]
        else:
            dummies_aligned = dummies.reindex(columns=self.one_hot_columns_, fill_value=0.0)

        X = np.hstack([scaled_numerics, dummies_aligned.values.astype(np.float64)])
        return X, y

    def fit_transform(self, df: pd.DataFrame, target_col: str = "Churn") -> Tuple[np.ndarray, Optional[np.ndarray]]:
        return self.fit(df, target_col=target_col).transform(df, target_col=target_col)

    def save_state(self, file_path: str):
        state = {
            "numeric_features": self.numeric_features,
            "categorical_features": self.categorical_features,
            "scaler_means": self.scaler_means,
            "scaler_stds": self.scaler_stds,
            "total_charges_median": self.total_charges_median,
            "one_hot_columns_": self.one_hot_columns_,
            "feature_names_": self.feature_names_,
            "is_fitted": self.is_fitted,
        }
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)

    def load_state(self, file_path: str):
        with open(file_path, "r", encoding="utf-8") as f:
            state = json.load(f)
        self.numeric_features = state["numeric_features"]
        self.categorical_features = state["categorical_features"]
        self.scaler_means = state["scaler_means"]
        self.scaler_stds = state["scaler_stds"]
        self.total_charges_median = state["total_charges_median"]
        self.one_hot_columns_ = state.get("one_hot_columns_") or state.get("one_hot_columns", [])
        self.feature_names_ = state.get("feature_names_") or state.get("feature_names", [])
        self.is_fitted = state.get("is_fitted", True)
        self.categorical_dummies_template = pd.DataFrame(columns=self.one_hot_columns_)


def stratified_train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    pos_indices = np.where(y == 1)[0]
    neg_indices = np.where(y == 0)[0]

    rng.shuffle(pos_indices)
    rng.shuffle(neg_indices)

    n_test_pos = int(np.round(len(pos_indices) * test_size))
    n_test_neg = int(np.round(len(neg_indices) * test_size))

    test_pos = pos_indices[:n_test_pos]
    train_pos = pos_indices[n_test_pos:]
    test_neg = neg_indices[:n_test_neg]
    train_neg = neg_indices[n_test_neg:]

    train_idx = np.concatenate([train_pos, train_neg])
    test_idx = np.concatenate([test_pos, test_neg])

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
