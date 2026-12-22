"""Load the saved pipeline and predict from one feature record."""

from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def predict_student(values: dict, model_path: str | Path | None = None) -> float:
    path = Path(model_path) if model_path else ROOT / "models" / "best_model.pkl"
    if not path.is_file():
        raise FileNotFoundError(f"Train the model first; model not found at {path}")
    model = joblib.load(path)
    expected = model.feature_names_in_.tolist()
    missing = [column for column in expected if column not in values]
    if missing:
        raise ValueError(f"Missing required feature values: {', '.join(missing)}")
    row = pd.DataFrame([{column: values[column] for column in expected}], columns=expected)
    return float(model.predict(row)[0])
