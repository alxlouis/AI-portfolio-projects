# ML Monitoring and Retraining Simulator

This project simulates production drift for a churn model over rolling monthly cohorts. It is built to showcase MLOps judgment, not just training:
- time-based dataset generation,
- baseline training on earlier cohorts,
- monthly performance monitoring,
- drift alerts using PSI,
- retraining and before/after comparison.

## Commands

```powershell
python -m ml_monitoring_simulator.simulator
uvicorn ml_monitoring_simulator.api:app --reload --port 8003
```

## API

### `GET /report`
- Returns the latest monitoring report in JSON.

### `GET /dashboard`
- Shows monthly drift/performance trends, alerts, and retraining deltas.

## Outputs

After running the simulator, this project writes:
- `ml_monitoring_simulator/artifacts/baseline_model.joblib`
- `ml_monitoring_simulator/artifacts/retrained_model.joblib` if retraining is triggered
- `ml_monitoring_simulator/artifacts/monitoring_report.json`

## What Makes This Portfolio-Ready
- Uses time-based splits and alert thresholds instead of a single random split.
- Demonstrates how drift and model decay can be tied to retraining decisions.
- Produces clear artifacts for a dashboard, incident review, or resume bullets.

