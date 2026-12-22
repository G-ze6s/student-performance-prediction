"""Report held-out metrics for an already fitted project model."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def print_report(path: str | Path = ROOT / "outputs" / "metrics.json") -> None:
    metrics = json.loads(Path(path).read_text(encoding="utf-8"))
    print(f"Model: {metrics['selected_model']} (selected by {metrics['selection_metric']})")
    for key in ("test_mae", "test_mse", "test_rmse", "test_r2"):
        print(f"{key}: {metrics[key]:.4f}")


if __name__ == "__main__":
    print_report()
