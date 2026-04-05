# Customer Churn Prediction + Retention Copilot

This project demonstrates a complete churn modeling workflow for a subscription business:
- synthetic data generation for a realistic SaaS customer base,
- model comparison across multiple classifiers,
- probability calibration and held-out evaluation,
- explanation-friendly risk drivers,
- retention action recommendations,
- FastAPI endpoints for prediction and dashboarding.

## Commands

```powershell
python -m customer_churn_copilot.training
uvicorn customer_churn_copilot.api:app --reload --port 8001
```

## API

### `POST /predict`

Sample request:

```json
{
  "customer_id": "acct-1042",
  "tenure_months": 5,
  "monthly_spend": 149.0,
  "support_tickets_90d": 6,
  "last_login_days": 18,
  "discount_rate": 0.22,
  "contract_type": "monthly",
  "payment_method": "invoice",
  "region": "emea",
  "product_tier": "pro",
  "nps_score": 12,
  "usage_hours_weekly": 2.8
}
```

### `GET /dashboard`
- Shows top-line churn metrics, segment counts, candidate model comparison, and model card notes.

## Outputs

After training, this project writes the following files into `customer_churn_copilot/artifacts/`:
- `churn_model.joblib`
- `metrics.json`
- `dashboard_snapshot.json`
- `model_card.md`

## What Makes This Portfolio-Ready
- Uses multiple candidate models instead of a single untuned baseline.
- Separates scoring from explanation so the model can evolve without breaking the business-facing copilot.
- Produces recruiter-friendly artifacts: metrics, model card, dashboard, and action-oriented predictions.

