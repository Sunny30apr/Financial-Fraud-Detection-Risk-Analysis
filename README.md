# Financial Fraud Detection & Risk Analysis

An end-to-end financial fraud risk modeling, SQLite alert monitoring, and SHAP explainability project built with simulated PaySim transaction data, tailored for risk consulting and analytics workflows.

> **Disclaimer:** This project uses simulated PaySim data and is intended for learning, portfolio demonstration, and risk analytics prototyping—not as a production banking or financial decision system.

---

## 1. Project Introduction

Financial institutions and risk consulting teams need transparent, auditable systems to flag suspicious transactions while balancing investigator workload against missed fraud. This repository provides a modular Python workflow that:

- Engineers domain-relevant transaction and balance-movement features from raw payment records.
- Trains and benchmarks multiple supervised classification models under severe class imbalance.
- Logs scored transactions into SQLite (`fraud_predictions.db`) and exposes SQL risk queries inside an interactive Streamlit dashboard.
- Generates SHAP global explainability plots (`reports/shap_summary.png`) to support analyst review and risk discussions.

---

## 2. Problem Statement

Fraudulent transactions in payment networks typically represent a tiny fraction of overall volume, creating severe class imbalance where naive accuracy is misleading. In addition, risk stakeholders require more than a raw probability score:

- **High Imbalance:** Fraud occurs in roughly **0.13%** of transactions in the PaySim dataset, making precision, recall, and Precision-Recall AUC (PR-AUC) critical evaluation metrics.
- **Decision & Triage Risk:** Setting an uncalibrated cutoff can flood analysts with false positives or allow high-value fraud to slip through.
- **Explainability & Auditability:** Risk reviewers need clear indicators of *why* a transaction looks unusual and structured logs to query flagged activity via SQL.

---

## 3. Dataset Description

The project is built around the **PaySim** synthetic mobile money transaction dataset (`data/transactions.csv`, excluded from Git due to size):

- **Scale & Imbalance:** Full PaySim contains millions of simulated records with an approximate **~0.13%** fraud rate (experiments in this project also used stratified samples such as `300,000` rows for faster local iteration).
- **Core Raw Columns (`11`):** `step`, `type`, `amount`, `nameOrig`, `oldbalanceOrg`, `newbalanceOrig`, `nameDest`, `oldbalanceDest`, `newbalanceDest`, `isFraud`, and `isFlaggedFraud`.
- **Transaction Types:** `PAYMENT`, `TRANSFER`, `CASH_OUT`, `DEBIT`, and `CASH_IN`.

---

## 4. Technologies Used

- **Language & Data Processing:** Python, Pandas, NumPy
- **Machine Learning:** Scikit-learn (`Pipeline`, `ColumnTransformer`, `LogisticRegression`, `RandomForestClassifier`), XGBoost (`XGBClassifier`), Joblib
- **Explainability & Visualization:** SHAP (`TreeExplainer`, summary plots), Matplotlib
- **Database & Dashboard:** SQLite3, SQL, Streamlit

---

## 5. Data Preprocessing

Implemented in `src/features.py` (`prepare_features`) and `src/train.py` (`stratified_sample`, `build_preprocessor`):

- **Stratified Sampling & Train/Val/Test Split:** Preserves the fraud ratio when subsampling (`--max-rows`) and splits data into train, validation, and held-out test sets.
- **Schema Validation & Deduplication:** Checks required columns (`REQUIRED_COLUMNS`), removes duplicate rows, coerces numeric fields (`step`, `amount`, origin/destination balances), and handles missing values safely.
- **Engineered Features:**
  - `hour_of_day` (`step % 24`) and `day_number` (`step // 24`)
  - `origin_balance_change` (`oldbalanceOrg - newbalanceOrig`) and `destination_balance_change` (`newbalanceDest - oldbalanceDest`)
  - `origin_balance_error` (`oldbalanceOrg - amount - newbalanceOrig`) and `destination_balance_error` (`newbalanceDest - oldbalanceDest - amount`)
- **Leakage & Identifier Removal:** Drops raw account IDs (`nameOrig`, `nameDest`), `isFlaggedFraud`, and the target (`isFraud`) from feature matrices; applies median imputation + `StandardScaler` to numeric features and most-frequent imputation + `OneHotEncoder` to `type`.

---

## 6. ML Algorithms

`src/train.py` trains and compares candidate models on validation PR-AUC and selects a F1-optimal decision threshold on the validation set:

- **Logistic Regression:** Linear baseline with `class_weight="balanced"` and standardized/one-hot encoded features.
- **Random Forest Classifier:** Ensemble of decision trees (`n_estimators=160`, `max_depth=16`, `min_samples_leaf=2`, `class_weight="balanced_subsample"`) capturing non-linear balance and transaction-type interactions.
- **XGBoost Classifier:** Gradient-boosted trees (`n_estimators=250`, `max_depth=6`, `learning_rate=0.08`) with imbalance scaling (`scale_pos_weight`).

---

## 7. Model Evaluation

In a `300,000`-row stratified run (`45,000` held-out test transactions, `~0.129%` fraud rate):

- **Selected Model:** `random_forest` (tuned threshold `~0.5500`)
- **Test PR-AUC:** `~0.9997` | **Test ROC-AUC:** `~1.0000`
- **Fraud Class (`1`) Metrics:** Precision `~0.9828`, Recall `~0.9828`, F1-score `~0.9828` (`57` true positives, `1` false positive, `1` false negative, `44,941` true negatives)

```bash
# 1. Train and evaluate models
python src/train.py --data data/transactions.csv --max-rows 300000

# 2. Generate SHAP summary plot
python src/explain.py --data data/transactions.csv

# 3. Launch Streamlit dashboard
streamlit run app.py
```

## 8. Dashboard Screenshots

- **SHAP Global Summary (`reports/shap_summary.png`):** Shows feature impact distribution across sampled transactions generated by `src/explain.py`.

  ![SHAP Global Summary](reports/shap_summary.png)

- **Transaction Scoring Tab (`docs/score_tab.png`):** Displays transaction input fields, engineered feature scoring via `prepare_features`, predicted fraud probability, and risk band (`Low`, `Medium`, `High`).

  ![Transaction Scoring Tab](docs/score_tab.png)

- **SQL Monitoring & Logs Tab (`docs/sql_monitoring_tab.png`):** Shows logged prediction metrics, average fraud probability by `transaction_type`, interactive SQL query execution (`sql/risk_queries.sql`), and CSV download.

  ![SQL Monitoring & Logs Tab](docs/sql_monitoring_tab.png)

## 9. Key Findings

- **Strong Tree-Based Performance Under Imbalance:** On a `300,000`-row stratified sample (`45,000` held-out test records, `~0.129%` fraud rate), `Random Forest` achieved `~0.9997` test PR-AUC and `~0.9828` precision/recall/F1 on fraud (`57` true positives, `1` false positive, `1` false negative), outperforming the linear baseline.
- **Balance Discrepancies & Transaction Context Matter:** Balance-movement and discrepancy signals (`origin_balance_error`, `destination_balance_error`, `origin_balance_change`) alongside `amount` and transaction `type` (`TRANSFER`, `CASH_OUT`, etc.) drive high-risk scoring in the PaySim simulation.
- **SQL Triage Improves Alert Visibility:** Querying `risk_band = 'High'`, counting `predicted_label = 1`, and aggregating mean probability per `transaction_type` helps risk reviewers prioritize cases and monitor alert volume cleanly.

## 10. Limitations and Future Improvements

- **Synthetic Dataset Constraints:** PaySim is simulated mobile-money data and does not capture real-world banking signals such as device/IP intelligence, transaction velocity, merchant risk, or historical account behavior.
- **SHAP Interpretation Caution:** SHAP values show how features push the model's output score—they do not automatically prove real-world fraud or investigative culpability.
- **Threshold Calibration & Drift Monitoring:** Decision cutoffs should be tuned using financial loss vs. investigator capacity costs, paired with ongoing data/prediction drift monitoring and automated tests for feature engineering and SQL queries.

## 11. Business, Risk & Governance Takeaway

- **False Positives vs. Missed Fraud Trade-Off:** Lowering the decision threshold catches more fraud (higher recall) but increases false positives, raising analyst review workload and customer friction. Raising the threshold reduces false alerts but risks missing high-impact fraud. Thresholds should be tuned using estimated loss-per-fraud vs. cost-per-alert.
- **Model & Data Controls:** Pairing ML probabilities with deterministic balance/amount control checks, persistent SQLite audit logs (`model_version`, `control_flags`, `review_status`), and SHAP explanations supports auditability and human-in-the-loop triage.
- **Production Readiness Requirements:** Before real-world banking deployment, additional controls are required—including transaction velocity/device telemetry, formal data/prediction drift thresholds, role-based access to audit logs, and periodic model re-validation.

