"""Train and evaluate fraud detection models on PaySim-style data."""

import argparse
import json
from pathlib import Path
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, classification_report, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

sys.path.append(str(Path(__file__).resolve().parent))
from features import TARGET, prepare_features

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"


def stratified_sample(df, target, max_rows, random_state=42):
    if max_rows is None or max_rows <= 0 or len(df) <= max_rows:
        return df.copy()

    # Maintain exact target proportions without groupby().apply() quirks
    parts = []
    for label, group in df.groupby(target, sort=False):
        n_take = max(1, min(len(group), round(max_rows * len(group) / len(df))))
        parts.append(group.sample(n=n_take, random_state=random_state))

    sampled = pd.concat(parts, axis=0)
    if len(sampled) > max_rows:
        sampled = sampled.sample(n=max_rows, random_state=random_state)

    return sampled.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def build_preprocessor(X):
    categorical = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical)
    ])
    return preprocessor


def get_models(scale_pos_weight=1.0):
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", solver="liblinear"
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=160, max_depth=16, min_samples_leaf=2,
            class_weight="balanced_subsample", n_jobs=-1,
            random_state=42
        ),
    }

    try:
        from xgboost import XGBClassifier
        models["xgboost"] = XGBClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )
    except ImportError:
        print("XGBoost not installed; skipping it. Install requirements to include XGBoost.")

    return models


def best_f1_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5
    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )
    return float(thresholds[int(np.nanargmax(f1_values))])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/transactions.csv")
    parser.add_argument("--max-rows", type=int, default=500000,
                        help="Stratified sample size for laptop-friendly training; use 0 for all rows.")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = ROOT / data_path

    if not data_path.exists():
        raise FileNotFoundError(
            f"Could not find {data_path}. Download the PaySim CSV and save it as data/transactions.csv."
        )

    print("Loading dataset...")
    raw = pd.read_csv(data_path)
    if args.max_rows and args.max_rows > 0:
        raw = stratified_sample(raw, TARGET, args.max_rows)

    print("Columns in raw:", raw.columns.tolist())
    print("Shape of raw:", raw.shape)

    y = raw[TARGET].astype(int)
    X = prepare_features(raw)

    print(f"Rows used: {len(X):,}")
    print(f"Fraud rate: {y.mean():.5%}")
    print("Splitting into train, validation and test sets...")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    results = []
    trained = {}

    for name, estimator in get_models(scale_pos_weight=scale_pos_weight).items():
        print(f"\nTraining {name}...")
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("model", estimator)
        ])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipeline.fit(X_train, y_train)

        val_prob = pipeline.predict_proba(X_val)[:, 1]
        val_ap = average_precision_score(y_val, val_prob)
        threshold = best_f1_threshold(y_val, val_prob)
        val_pred = (val_prob >= threshold).astype(int)
        val_f1 = f1_score(y_val, val_pred, zero_division=0)

        results.append({
            "model": name,
            "validation_pr_auc": float(val_ap),
            "validation_f1_at_selected_threshold": float(val_f1),
            "threshold": float(threshold)
        })
        trained[name] = (pipeline, threshold)
        print(f"Validation PR-AUC: {val_ap:.5f} | F1: {val_f1:.5f} | threshold: {threshold:.5f}")

    results_df = pd.DataFrame(results).sort_values(
        "validation_pr_auc", ascending=False
    )
    best_name = results_df.iloc[0]["model"]
    best_pipeline, threshold = trained[best_name]

    print(f"\nSelected model: {best_name}")
    test_prob = best_pipeline.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= threshold).astype(int)

    metrics = {
        "selected_model": best_name,
        "threshold": float(threshold),
        "test_precision": float(precision_score(y_test, test_pred, zero_division=0)),
        "test_recall": float(recall_score(y_test, test_pred, zero_division=0)),
        "test_f1": float(f1_score(y_test, test_pred, zero_division=0)),
        "test_pr_auc": float(average_precision_score(y_test, test_prob)),
        "test_roc_auc": float(roc_auc_score(y_test, test_prob)),
        "confusion_matrix": confusion_matrix(y_test, test_pred).tolist(),
        "test_rows": int(len(y_test)),
        "fraud_rate_in_sample": float(y.mean()),
        "note": "Metrics are from a held-out test split of simulated PaySim data."
    }

    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    joblib.dump(best_pipeline, MODEL_DIR / "fraud_pipeline.joblib")
    with open(MODEL_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    results_df.to_csv(REPORT_DIR / "model_comparison.csv", index=False)

    with open(REPORT_DIR / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\nTEST RESULTS")
    print(json.dumps(metrics, indent=2))
    print("\nClassification report:")
    print(classification_report(y_test, test_pred, zero_division=0))
    print(f"\nSaved model to: {MODEL_DIR / 'fraud_pipeline.joblib'}")


if __name__ == "__main__":
    main()
