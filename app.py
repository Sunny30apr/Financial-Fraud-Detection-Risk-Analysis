"""Streamlit dashboard for the fraud detection model."""

from pathlib import Path
import json
import sqlite3
import sys

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from features import TARGET, prepare_features

MODEL_PATH = ROOT / "models" / "fraud_pipeline.joblib"
META_PATH = ROOT / "models" / "metadata.json"
DB_PATH = ROOT / "fraud_predictions.db"


st.set_page_config(page_title="Fraud Risk Monitor", page_icon="🔎", layout="wide")


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                transaction_type TEXT,
                amount REAL,
                fraud_probability REAL,
                predicted_label INTEGER,
                risk_band TEXT,
                model_version TEXT DEFAULT 'unknown',
                control_flags TEXT DEFAULT 'NONE',
                review_status TEXT DEFAULT 'Pending Review'
            )
        """)

        # Safe migration if an older prediction_logs table already exists
        existing_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(prediction_logs)").fetchall()
        }
        migrations = {
            "model_version": "ALTER TABLE prediction_logs ADD COLUMN model_version TEXT DEFAULT 'unknown'",
            "control_flags": "ALTER TABLE prediction_logs ADD COLUMN control_flags TEXT DEFAULT 'NONE'",
            "review_status": "ALTER TABLE prediction_logs ADD COLUMN review_status TEXT DEFAULT 'Pending Review'",
        }
        for col, sql_stmt in migrations.items():
            if col not in existing_cols:
                conn.execute(sql_stmt)


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists() or not META_PATH.exists():
        return None, None
    return joblib.load(MODEL_PATH), json.loads(META_PATH.read_text(encoding="utf-8"))


def run_control_checks(
    tx_type: str,
    amount: float,
    old_org: float,
    new_org: float,
    old_dest: float,
    new_dest: float,
) -> list[str]:
    """Return human-readable control/exception flags for analyst review."""
    flags = []

    if amount <= 0:
        flags.append("NON_POSITIVE_AMOUNT: Transaction amount is zero or negative.")

    if tx_type in {"TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT"} and amount > old_org:
        flags.append("EXCEEDS_SENDER_BALANCE: Amount exceeds sender's opening balance.")

    expected_org_change = old_org - new_org
    if abs(expected_org_change - amount) > 1e-2 and tx_type in {"TRANSFER", "CASH_OUT"}:
        flags.append("SENDER_BALANCE_MISMATCH: Sender balance change differs from transaction amount.")

    if old_org == 0 and new_org == 0 and amount > 10000:
        flags.append("ZERO_BALANCE_HIGH_VALUE: High-value transaction with zero sender balance before/after.")

    if new_dest < 0 or new_org < 0 or old_dest < 0 or old_org < 0:
        flags.append("NEGATIVE_BALANCE_ANOMALY: Negative account balance detected.")

    return flags


init_db()
pipeline, metadata = load_artifacts()

st.title("Financial Fraud Detection & Risk Analysis")
st.caption("Portfolio demonstration using simulated PaySim transaction data.")

if pipeline is None:
    st.error("Trained model not found. Run: python src/train.py --data data/transactions.csv")
    st.stop()

st.sidebar.header("Model information")
st.sidebar.write(f"Selected model: **{metadata['selected_model']}**")
st.sidebar.write(f"Decision threshold: **{metadata['threshold']:.4f}**")
st.sidebar.caption("This is a learning demo, not a production banking system.")

tab1, tab2 = st.tabs(["Score a transaction", "Monitoring & prediction logs"])

with tab1:
    st.subheader("Enter transaction details")
    c1, c2 = st.columns(2)

    with c1:
        step = st.number_input("Transaction step", min_value=1, value=100, step=1)
        tx_type = st.selectbox(
            "Transaction type",
            ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"],
        )
        amount = st.number_input("Transaction amount", min_value=0.0, value=5000.0, step=500.0)
        old_org = st.number_input("Sender old balance", min_value=0.0, value=10000.0, step=500.0)

    with c2:
        new_org = st.number_input("Sender new balance", min_value=0.0, value=5000.0, step=500.0)
        old_dest = st.number_input("Receiver old balance", min_value=0.0, value=2000.0, step=500.0)
        new_dest = st.number_input("Receiver new balance", min_value=0.0, value=7000.0, step=500.0)

    if st.button("Analyse transaction", type="primary"):
        raw_transaction = pd.DataFrame([{
            "step": step,
            "type": tx_type,
            "amount": amount,
            "nameOrig": "C_INPUT",
            "oldbalanceOrg": old_org,
            "newbalanceOrig": new_org,
            "nameDest": "C_DEST",
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest,
            TARGET: 0,
            "isFlaggedFraud": 0,
        }])

        features_df = prepare_features(raw_transaction)
        probability = float(pipeline.predict_proba(features_df)[0, 1])
        threshold = float(metadata["threshold"])
        model_version = f"{metadata.get('selected_model', 'model')}_v1"

        if probability >= threshold:
            label, risk, review_status = 1, "High", "Escalated"
        elif probability >= threshold * 0.5:
            label, risk, review_status = 0, "Medium", "Pending Review"
        else:
            label, risk, review_status = 0, "Low", "Cleared"

        control_flags = run_control_checks(tx_type, amount, old_org, new_org, old_dest, new_dest)
        flags_text = " | ".join(control_flags) if control_flags else "NONE"

        st.metric("Estimated fraud probability", f"{probability:.2%}")
        if risk == "High":
            st.error("High risk: escalate this transaction for analyst review.")
        elif risk == "Medium":
            st.warning("Medium risk: secondary verification or control check recommended.")
        else:
            st.success("Low risk under this model's current threshold.")

        st.write(f"Risk band: **{risk}** | Initial workflow status: **{review_status}**")

        if control_flags:
            st.warning("Control / Exception Flags Triggered:\n- " + "\n- ".join(control_flags))
        else:
            st.caption("No rule/balance control exceptions triggered on input fields.")

        st.caption("Risk bands are illustrative and should be calibrated using business costs and investigation capacity.")

        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                """
                INSERT INTO prediction_logs
                (transaction_type, amount, fraud_probability, predicted_label, risk_band, model_version, control_flags, review_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (tx_type, amount, probability, label, risk, model_version, flags_text, review_status),
            )

with tab2:
    st.subheader("Prediction monitoring & SQL risk analytics")

    with sqlite3.connect(DB_PATH) as conn:
        logs = pd.read_sql_query(
            "SELECT * FROM prediction_logs ORDER BY created_at DESC LIMIT 500",
            conn,
        )

        flagged_total = int(
            pd.read_sql_query(
                "SELECT COUNT(*) AS total_flagged FROM prediction_logs WHERE predicted_label = 1",
                conn,
            )["total_flagged"].iloc[0]
        )

        avg_by_type = pd.read_sql_query(
            """
            SELECT
                transaction_type,
                COUNT(*) AS txn_count,
                ROUND(AVG(fraud_probability), 4) AS avg_probability,
                SUM(CASE WHEN predicted_label = 1 THEN 1 ELSE 0 END) AS flagged_count
            FROM prediction_logs
            GROUP BY transaction_type
            ORDER BY avg_probability DESC
            """,
            conn,
        )

    if logs.empty:
        st.info("No predictions have been logged yet. Score a transaction first.")
    else:
        a, b, c = st.columns(3)
        a.metric("Predictions logged", len(logs))
        b.metric("Total flagged (predicted_label = 1)", flagged_total)
        c.metric("Average estimated fraud probability", f"{logs['fraud_probability'].mean():.2%}")

        observed_flag_rate = float(logs["predicted_label"].mean())
        baseline_rate = 0.0013
        st.caption(
            f"Governance check: Logged flagged rate is **{observed_flag_rate:.2%}** "
            f"(reference PaySim fraud baseline is **~{baseline_rate:.2%}**; "
            f"high rate in small manual test batches is expected)."
        )

        st.markdown("### Average fraud probability by transaction type")
        st.dataframe(avg_by_type, use_container_width=True)

        st.markdown("### SQL query explorer")
        queries = {
            "High-risk transactions (risk_band = 'High')": """
                SELECT id, created_at, transaction_type, amount, fraud_probability, predicted_label, risk_band
                FROM prediction_logs
                WHERE risk_band = 'High'
                ORDER BY fraud_probability DESC;
            """,
            "Total flagged count (predicted_label = 1)": """
                SELECT COUNT(*) AS flagged_transactions
                FROM prediction_logs
                WHERE predicted_label = 1;
            """,
            "Average fraud probability by transaction type": """
                SELECT
                    transaction_type,
                    COUNT(*) AS total_txns,
                    AVG(fraud_probability) AS avg_probability
                FROM prediction_logs
                GROUP BY transaction_type
                ORDER BY avg_probability DESC;
            """,
            "Pending & escalated cases with control exceptions": """
                SELECT id, created_at, transaction_type, amount, fraud_probability,
                       risk_band, review_status, control_flags, model_version
                FROM prediction_logs
                WHERE review_status IN ('Pending Review', 'Escalated')
                   OR control_flags != 'NONE'
                ORDER BY fraud_probability DESC;
            """,
        }

        selected_q = st.selectbox("Select a SQL query to inspect & run", list(queries.keys()))
        st.code(queries[selected_q].strip(), language="sql")

        with sqlite3.connect(DB_PATH) as conn:
            q_result = pd.read_sql_query(queries[selected_q], conn)
        st.dataframe(q_result, use_container_width=True)

        st.markdown("### Recent prediction logs")
        st.dataframe(logs, use_container_width=True)
        st.download_button(
            "Download prediction log CSV",
            logs.to_csv(index=False).encode("utf-8"),
            file_name="fraud_prediction_logs.csv",
            mime="text/csv",
        )

with st.expander("Held-out model evaluation"):
    st.json(metadata)