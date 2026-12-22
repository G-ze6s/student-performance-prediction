"""Compare candidate regressors and save the CV-selected fitted pipeline."""

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from data_preprocessing import build_preprocessor, load_data, split_features_target


ROOT = Path(__file__).resolve().parents[1]


def train(data_path: str | Path | None = None) -> dict:
    data_path = Path(data_path) if data_path else ROOT / "dataset" / "student-mat.csv"
    output_dir, model_dir = ROOT / "outputs", ROOT / "models"
    output_dir.mkdir(exist_ok=True)
    model_dir.mkdir(exist_ok=True)
    data = load_data(data_path)
    X, y = split_features_target(data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    candidates = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    for name, estimator in candidates.items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("regressor", estimator),
        ])
        scores = -cross_val_score(pipeline, X_train, y_train, cv=cv,
                                  scoring="neg_mean_absolute_error", n_jobs=1)
        results.append({"name": name, "cv_mae": float(scores.mean()),
                        "cv_mae_std": float(scores.std()), "estimator": estimator})
        print(f"{name}: CV MAE {scores.mean():.3f} (+/- {scores.std():.3f})")

    best = min(results, key=lambda item: item["cv_mae"])
    model = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        ("regressor", best["estimator"]),
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    metrics = {
        "selected_model": best["name"],
        "selection_metric": "5-fold training CV MAE",
        "test_mae": float(mean_absolute_error(y_test, predictions)),
        "test_mse": float(mse),
        "test_rmse": float(mse ** 0.5),
        "test_r2": float(r2_score(y_test, predictions)),
        "test_rows": int(len(y_test)),
        "feature_columns": X.columns.tolist(),
        "cv_results": [{k: item[k] for k in ("name", "cv_mae", "cv_mae_std")} for item in results],
    }
    joblib.dump(model, model_dir / "best_model.pkl")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    comparison = pd.DataFrame(metrics["cv_results"]).sort_values("cv_mae")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(comparison["name"], comparison["cv_mae"], xerr=comparison["cv_mae_std"], color="#3977a8")
    ax.invert_yaxis(); ax.set_xlabel("5-fold CV MAE (lower is better)"); ax.set_title("Training model comparison")
    fig.tight_layout(); fig.savefig(output_dir / "model_comparison.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, predictions, alpha=.75, color="#3977a8")
    ax.plot([0, 20], [0, 20], "--", color="#d45b4c")
    ax.set(xlabel="Actual G3", ylabel="Predicted G3", title=f"Actual vs predicted: {best['name']}", xlim=(-1, 21), ylim=(-1, 21))
    fig.tight_layout(); fig.savefig(output_dir / "actual_vs_predicted.png", dpi=150); plt.close(fig)
    print(f"Selected {best['name']} by CV MAE; held-out test MAE={metrics['test_mae']:.3f}, RMSE={metrics['test_rmse']:.3f}, R²={metrics['test_r2']:.3f}")
    return metrics


if __name__ == "__main__":
    train()
