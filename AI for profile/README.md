# AI Portfolio: Applied ML, RAG, and MLOps

This repository is a portfolio-focused AI project suite for an ML/AI engineer profile. It combines three practical projects in one repo so recruiters and hiring managers can quickly see breadth across classic machine learning, retrieval-augmented generation, and production monitoring.

## Screenshots

Add your dashboard images to `docs/screenshots/` using the filenames below so they render automatically on GitHub.

| Project | Suggested Screenshot |
| --- | --- |
| Customer Churn Prediction + Retention Copilot | `docs/screenshots/churn-dashboard.png` |
| Policy RAG Assistant + Evaluation | `docs/screenshots/rag-dashboard.png` |
| ML Monitoring and Retraining Simulator | `docs/screenshots/monitoring-dashboard.png` |

### Customer Churn Dashboard

![Customer Churn Dashboard](docs/screenshots/churn-dashboard.png)

### Policy RAG Dashboard

![Policy RAG Dashboard](docs/screenshots/rag-dashboard.png)

### ML Monitoring Dashboard

![ML Monitoring Dashboard](docs/screenshots/monitoring-dashboard.png)

## Why This Repo Stands Out

- It goes beyond toy chatbots and covers three different AI skill areas.
- Each project includes a runnable API, a polished dashboard, and offline evaluation artifacts.
- The repo is built to be demoed locally, pushed to GitHub, and translated directly into resume bullets.

## Portfolio Highlights

| Project | What It Demonstrates | Best Result |
| --- | --- | --- |
| Customer Churn Prediction + Retention Copilot | Feature engineering, model comparison, calibration, explainability, retention actioning | `ROC-AUC 0.8452`, `F1 0.7613` |
| Policy RAG Assistant + Evaluation | Retrieval, chunking, citation grounding, offline evaluation | Phrase recall improved from `0.75` to `1.00`, citation hit rate `1.00` |
| ML Monitoring and Retraining Simulator | Time-based evaluation, drift detection, alerting, retraining decisions | Retraining improved holdout `ROC-AUC +0.0339` and `F1 +0.0146` |

## Projects

### 1. Customer Churn Prediction + Retention Copilot

Business-style churn scoring for a SaaS customer base with model comparison and action-oriented explanations.

What is included:
- Synthetic tabular customer dataset generation
- Logistic regression, random forest, and gradient boosting comparison
- Probability calibration and evaluation reporting
- Risk drivers and retention recommendations
- FastAPI prediction endpoint and visual dashboard

Key files:
- `customer_churn_copilot/api.py`
- `customer_churn_copilot/training.py`
- `customer_churn_copilot/artifacts/metrics.json`

### 2. Policy RAG Assistant + Evaluation

A retrieval-backed question-answering app over a policy corpus with citations and offline evaluation.

What is included:
- Markdown document ingestion and chunking
- TF-IDF retrieval index
- Citation-aware answering
- Baseline vs RAG evaluation
- FastAPI question-answering endpoint and evaluation dashboard

Key files:
- `policy_rag_assistant/api.py`
- `policy_rag_assistant/evaluation.py`
- `policy_rag_assistant/artifacts/eval_report.json`

### 3. ML Monitoring and Retraining Simulator

A mini MLOps project that simulates performance decay, drift alerts, and retraining impact over time.

What is included:
- Time-based synthetic churn dataset generation
- Reference-vs-monitoring cohort evaluation
- PSI-based drift detection
- Alert generation and retraining trigger logic
- FastAPI monitoring dashboard and JSON report endpoint

Key files:
- `ml_monitoring_simulator/api.py`
- `ml_monitoring_simulator/simulator.py`
- `ml_monitoring_simulator/artifacts/monitoring_report.json`

## Tech Stack

- `Python`
- `FastAPI`
- `scikit-learn`
- `pandas`
- `numpy`
- `joblib`
- Simple HTML/CSS dashboards for demo screenshots

## Quick Start

### 1. Install dependencies

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

### 2. Generate all artifacts

```powershell
python bootstrap_portfolio.py
```

### 3. Run the APIs

Open each app in a separate terminal:

```powershell
uvicorn customer_churn_copilot.api:app --reload --port 8001
uvicorn policy_rag_assistant.api:app --reload --port 8002
uvicorn ml_monitoring_simulator.api:app --reload --port 8003
```

### 4. Open the dashboards

- Churn dashboard: `http://127.0.0.1:8001/dashboard`
- Churn docs: `http://127.0.0.1:8001/docs`
- RAG dashboard: `http://127.0.0.1:8002/dashboard`
- RAG docs: `http://127.0.0.1:8002/docs`
- Monitoring dashboard: `http://127.0.0.1:8003/dashboard`
- Monitoring report API: `http://127.0.0.1:8003/report`

## Demo Flow

### Churn project
1. Open the dashboard and capture the model comparison screenshot.
2. Use `POST /predict` in `/docs` with a high-risk customer example.
3. Show the predicted churn probability, top drivers, and retention actions.

### RAG project
1. Open the dashboard and show baseline vs RAG evaluation results.
2. Use `POST /ask` in `/docs` with a policy question.
3. Show the answer plus citations to grounded source chunks.

### Monitoring project
1. Open the dashboard and explain the monthly drift progression.
2. Open `/report` to show the raw monitoring JSON output.
3. Highlight that retraining improved holdout ROC-AUC and F1.

## Validation

Run the test suite with:

```powershell
python -m unittest discover
```

This repo also includes a GitHub Actions workflow that runs the setup, artifact generation, and test suite on push and pull request.

## Repo Structure

```text
.
|-- bootstrap_portfolio.py
|-- requirements.txt
|-- customer_churn_copilot/
|-- policy_rag_assistant/
|-- ml_monitoring_simulator/
|-- .github/workflows/
`-- PROFILE_COPY.md
```

## GitHub Presentation Tips

- Add one screenshot from each dashboard near the top of this README after pushing the repo.
- Pin this repository on your GitHub profile.
- Use the short description from `PROFILE_COPY.md` as the GitHub repo description.
- Add topics such as `machine-learning`, `rag`, `fastapi`, `mlops`, `python`, and `portfolio-project`.

## Suggested Screenshot Order

1. Churn dashboard hero and model scoreboard
2. Churn `/predict` result from Swagger UI
3. RAG evaluation dashboard
4. RAG `/ask` result with citations
5. Monitoring dashboard with alerts and holdout comparison

## What This Repo Signals

- End-to-end ML system design, not just notebook experiments
- LLM application evaluation with citations and retrieval grounding
- Operational thinking around drift, alerts, and retraining
- Ability to package technical work into API demos and portfolio artifacts

## Resume-Ready Outcomes

- Built an end-to-end churn prediction system with model comparison, calibration, and retention guidance; achieved `0.8452` ROC-AUC and `0.7613` F1 on held-out data.
- Developed a retrieval-augmented QA assistant with grounded citations and offline evaluation, improving phrase recall from `0.75` to `1.00`.
- Created an ML monitoring simulator for drift detection and retraining decisions; retraining improved holdout ROC-AUC by `0.0339` and F1 by `0.0146`.

## More Reusable Copy

Ready-to-paste GitHub, LinkedIn, and resume text is available in `PROFILE_COPY.md`.
