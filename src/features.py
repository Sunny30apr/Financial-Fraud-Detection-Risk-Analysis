"""Feature preparation for the PaySim-style transaction dataset."""

import pandas as pd

TARGET = "isFraud"

REQUIRED_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    TARGET,
]


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create features using the columns available in the PaySim dataset."""
    missing = [col for col in REQUIRED_COLUMNS if col not in data.columns]
    if missing:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(missing)
            + ". Check the dataset and column names."
        )

    df = data.copy().drop_duplicates()

    numeric_cols = [
        "step",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # Basic time and transaction features
    df["hour_of_day"] = (df["step"] % 24).astype("int16")
    df["day_number"] = (df["step"] // 24).astype("int32")

    # Retrospective balance movement features
    df["origin_balance_change"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
    df["destination_balance_change"] = df["newbalanceDest"] - df["oldbalanceDest"]
    df["origin_balance_error"] = (
        df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
    )
    df["destination_balance_error"] = (
        df["newbalanceDest"] - df["oldbalanceDest"] - df["amount"]
    )

    # Avoid raw account identifiers and target leakage columns.
    drop_cols = [
        "nameOrig",
        "nameDest",
        "isFlaggedFraud",
        TARGET,
    ]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Ensure consistent types and safe missing-value handling.
    if "type" in X.columns:
        X["type"] = X["type"].astype("string").fillna("UNKNOWN").astype(str)

    return X