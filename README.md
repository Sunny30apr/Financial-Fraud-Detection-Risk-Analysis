# Financial Fraud Detection & Risk Analysis

A learning/portfolio project that uses transaction data to train a fraud classifier, evaluate it with metrics suitable for imbalanced data, and expose predictions through a Streamlit dashboard.

## Dataset

This starter project is configured for the PaySim dataset. Download the CSV from:
https://www.kaggle.com/datasets/ealaxi/paysim1

Place the downloaded file at `data/transactions.csv`.

Expected columns:
- `step`, `type`, `amount`
- `oldbalanceOrg`, `newbalanceOrig`
- `oldbalanceDest`, `newbalanceDest`
- `isFraud`

The dataset is simulated, not real bank customer data.

## Setup (Windows PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train and evaluate

```powershell
python src/train.py --data data/transactions.csv
```

The training script:
- validates the expected columns
- performs a stratified train/validation/test split
- optionally takes a stratified sample for faster laptop training
- compares Logistic Regression, Random Forest, and XGBoost (if installed)
- selects a model using validation Average Precision (PR-AUC)
- selects a probability threshold using validation F1
- reports test precision, recall, F1, PR-AUC, ROC-AUC and confusion matrix
- saves the model and metadata in `models/` and reports in `reports/`

For a faster first run:
```powershell
python src/train.py --data data/transactions.csv --max-rows 300000
```

## Run the dashboard

```powershell
streamlit run app.py
```

The dashboard supports manual transaction scoring and stores prediction logs in a local SQLite database.

## SHAP explanation

After training:
```powershell
python src/explain.py --data data/transactions.csv
```

This creates a SHAP summary plot in `reports/shap_summary.png` when the installed SHAP version and selected model support the explainer.

## Important project limitations

- PaySim is simulated data; results do not prove performance on real bank transactions.
- This is a portfolio/learning demonstration, not a production banking control.
- Balance-difference features use post-transaction balances. They are suitable for retrospective monitoring, but may not be available when a bank must approve a transaction in real time.
- Risk bands are illustrative. A real bank would set thresholds based on fraud losses, investigation capacity, customer impact and regulatory requirements.
- Do not claim that the model prevented a real amount of financial loss. Report measured results on the held-out test data only.
