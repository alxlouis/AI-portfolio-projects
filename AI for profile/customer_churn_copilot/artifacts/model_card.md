# Churn Model Card

## Summary
- Selected model: `logistic_regression`
- Evaluation ROC-AUC: `0.8452`
- Evaluation F1: `0.7613`
- Evaluation Brier Score: `0.1606`

## Candidate Models
- `logistic_regression`: ROC-AUC `0.8453`, F1 `0.7613`, Brier `0.1605`
- `random_forest`: ROC-AUC `0.825`, F1 `0.7298`, Brier `0.1802`
- `gradient_boosting`: ROC-AUC `0.8297`, F1 `0.7478`, Brier `0.1681`

## Top Risk Signals
- `nps_score` importance: `0.1275`
- `last_login_days` importance: `0.0786`
- `monthly_spend` importance: `0.0655`
- `tenure_months` importance: `0.0364`
- `usage_hours_weekly` importance: `0.0303`
- `support_tickets_90d` importance: `0.0164`
- `discount_rate` importance: `0.0099`
- `contract_type` importance: `0.0098`

## Limits and Responsible Use
- This model is trained on synthetic data and should be adapted before production use.
- Retention actions are guidance for customer success teams, not fully automated interventions.
- Monitor calibration and fairness if the feature mix or customer segments change over time.
