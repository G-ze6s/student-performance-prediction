"""Data loading and preprocessing shared by training and inference."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET = "G3"
LEAKAGE_COLUMNS = ["G1", "G2"]


def load_data(path: str | Path) -> pd.DataFrame:
    """Load the UCI file; support both the original semicolon and comma copies."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    with path.open("r", encoding="utf-8-sig") as handle:
        header = handle.readline()
    separator = ";" if header.count(";") > header.count(",") else ","
    data = pd.read_csv(path, sep=separator)
    if TARGET not in data.columns:
        raise ValueError(f"Expected target column {TARGET!r}; found {list(data.columns)}")
    return data


def split_features_target(data: pd.DataFrame):
    if TARGET not in data:
        raise ValueError(f"Dataset must contain {TARGET!r}")
    features = data.drop(columns=[TARGET, *[c for c in LEAKAGE_COLUMNS if c in data]])
    return features, data[TARGET]


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = features.select_dtypes(exclude="number").columns.tolist()
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])
