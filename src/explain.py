"""Generate a SHAP summary plot for the selected trained model."""

import argparse
from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap

sys.path.append(str(Path(__file__).resolve().parent))
from features import prepare_features

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/transactions.csv")
    parser.add_argument("--rows", type=int, default=300)
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = ROOT / data_path

    model_path = ROOT / "models" / "fraud_pipeline.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Train the model first using src/train.py")

    raw = pd.read_csv(data_path)
    sample = raw.sample(n=min(args.rows, len(raw)), random_state=42)
    X = prepare_features(sample)

    pipeline = joblib.load(model_path)
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]

    transformed = preprocessor.transform(X)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    feature_names = preprocessor.get_feature_names_out()
    background = transformed[:min(100, len(transformed))]
    explain_rows = transformed[:min(100, len(transformed))]

    explainer = shap.Explainer(estimator, background, feature_names=feature_names)
    values = explainer(explain_rows)

    out_dir = ROOT / "reports"
    out_dir.mkdir(exist_ok=True)
    shap.summary_plot(values, features=explain_rows, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary.png", dpi=180, bbox_inches="tight")
    print(f"Saved SHAP plot to {out_dir / 'shap_summary.png'}")


if __name__ == "__main__":
    main()
