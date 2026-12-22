"""Command line entry point for data inspection and model training."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from data_preprocessing import load_data, split_features_target
from train import train
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def main():
    data = load_data(ROOT / "dataset" / "student-mat.csv")
    X, y = split_features_target(data)
    print(f"Dataset shape: {data.shape}")
    print(f"Columns: {', '.join(data.columns)}")
    print(f"Missing values: {int(data.isna().sum().sum())}; duplicate rows: {int(data.duplicated().sum())}")
    print("Descriptive statistics:\n", data.describe(include="all").transpose().to_string())
    print("Grade distribution:\n", y.value_counts().sort_index().to_string())
    print("Study time, failures, absences by mean G3:\n", data.groupby(["studytime", "failures"], dropna=False)["G3"].mean().round(2).to_string())
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.countplot(data=data, x="G3", color="#3977a8", ax=ax)
    ax.set(title="Final Mathematics grade distribution", xlabel="G3", ylabel="Students")
    fig.tight_layout(); fig.savefig(outputs / "grade_distribution.png", dpi=150); plt.close(fig)
    numeric = data.select_dtypes(include="number")
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(numeric.corr(), cmap="vlag", center=0, ax=ax)
    ax.set_title("Correlations among numeric variables")
    fig.tight_layout(); fig.savefig(outputs / "correlation_heatmap.png", dpi=150); plt.close(fig)
    train()


if __name__ == "__main__":
    main()
