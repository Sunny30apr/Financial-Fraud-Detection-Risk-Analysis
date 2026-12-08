-- 1. High-risk transactions requiring analyst review
SELECT
    id,
    created_at,
    transaction_type,
    amount,
    ROUND(fraud_probability * 100, 2) AS fraud_probability_pct,
    predicted_label,
    risk_band
FROM prediction_logs
WHERE risk_band = 'High'
ORDER BY fraud_probability DESC, created_at DESC;

-- 2. Total number of flagged transactions
SELECT COUNT(*) AS total_flagged_transactions
FROM prediction_logs
WHERE predicted_label = 1;

-- 3. Average fraud probability by transaction type
SELECT
    transaction_type,
    COUNT(*) AS txn_count,
    ROUND(AVG(fraud_probability), 4) AS avg_probability,
    SUM(CASE WHEN predicted_label = 1 THEN 1 ELSE 0 END) AS flagged_count
FROM prediction_logs
GROUP BY transaction_type
ORDER BY avg_probability DESC;