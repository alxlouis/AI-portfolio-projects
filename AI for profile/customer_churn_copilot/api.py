from __future__ import annotations

from html import escape

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from customer_churn_copilot.schemas import CustomerFeatures, PredictionResponse, model_to_dict
from customer_churn_copilot.training import ensure_artifacts, score_payload


app = FastAPI(
    title="Customer Churn Prediction + Retention Copilot",
    description="Predict churn, explain risk factors, and suggest retention actions.",
)


@app.on_event("startup")
def startup_event() -> None:
    ensure_artifacts()


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "Customer Churn Prediction + Retention Copilot",
        "dashboard": "/dashboard",
        "predict": "/predict",
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures) -> dict[str, object]:
    payload = model_to_dict(customer)
    return score_payload(payload)


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard() -> str:
    bundle = ensure_artifacts()
    snapshot = bundle["dashboard_snapshot"]
    total_accounts = max(sum(snapshot["segment_counts"].values()), 1)
    churn_rate_pct = snapshot["churn_rate"] * 100
    best_model_name = bundle["best_model_name"]
    max_importance = max(
        (row["importance"] for row in snapshot["feature_importance"]),
        default=1.0,
    )

    segment_cards = "".join(
        (
            "<article class='segment-card'>"
            f"<div class='segment-label'>{escape(segment.title())}</div>"
            f"<div class='segment-count'>{count}</div>"
            f"<div class='segment-share'>{(count / total_accounts) * 100:.1f}% of accounts</div>"
            "<div class='meter'><span style='width:"
            f"{(count / total_accounts) * 100:.1f}%'></span></div>"
            "</article>"
        )
        for segment, count in snapshot["segment_counts"].items()
    )
    candidate_rows = "".join(
        (
            "<tr>"
            f"<td><strong>{escape(model_name.replace('_', ' ').title())}</strong>"
            f"{' <span class=\"winner-chip\">winner</span>' if model_name == best_model_name else ''}</td>"
            f"<td>{metrics['roc_auc']:.4f}</td>"
            f"<td>{metrics['f1']:.4f}</td>"
            f"<td>{metrics['precision']:.4f}</td>"
            f"<td>{metrics['brier_score']:.4f}</td>"
            "</tr>"
        )
        for model_name, metrics in snapshot["candidate_metrics"].items()
    )
    importance_rows = "".join(
        (
            "<article class='signal-row'>"
            f"<div class='signal-copy'><strong>{escape(row['feature'].replace('_', ' ').title())}</strong>"
            f"<span>{row['importance']:.4f} importance</span></div>"
            "<div class='signal-bar'><span style='width:"
            f"{(row['importance'] / max_importance) * 100:.1f}%'></span></div>"
            "</article>"
        )
        for row in snapshot["feature_importance"]
    )

    return f"""
    <html>
      <head>
        <title>Churn Dashboard</title>
        <style>
          :root {{
            --bg: #f6efe4;
            --paper: rgba(255, 252, 247, 0.88);
            --ink: #14202a;
            --muted: #5c6974;
            --accent: #d06f3c;
            --teal: #176b68;
            --line: rgba(20, 32, 42, 0.12);
            --shadow: 0 24px 60px rgba(28, 35, 43, 0.12);
          }}
          * {{ box-sizing: border-box; }}
          body {{
            margin: 0;
            color: var(--ink);
            font-family: "Aptos", "Trebuchet MS", sans-serif;
            background:
              radial-gradient(circle at top left, rgba(208, 111, 60, 0.18), transparent 26%),
              radial-gradient(circle at 85% 15%, rgba(23, 107, 104, 0.18), transparent 22%),
              linear-gradient(180deg, #f8f1e7 0%, #f3ece2 100%);
          }}
          .shell {{
            width: min(1180px, calc(100vw - 32px));
            margin: 24px auto 48px;
          }}
          .hero {{
            background: linear-gradient(135deg, rgba(20, 32, 42, 0.98), rgba(31, 52, 60, 0.96));
            color: #f8f4ef;
            border-radius: 28px;
            padding: 32px;
            position: relative;
            overflow: hidden;
            box-shadow: var(--shadow);
          }}
          .hero::after {{
            content: "";
            position: absolute;
            inset: auto -120px -120px auto;
            width: 320px;
            height: 320px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(208, 111, 60, 0.35), transparent 70%);
          }}
          .eyebrow {{
            display: inline-flex;
            gap: 8px;
            align-items: center;
            padding: 8px 12px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.12);
            font-size: 12px;
            letter-spacing: 0.12em;
            text-transform: uppercase;
          }}
          h1 {{
            margin: 18px 0 12px;
            font-size: clamp(2.2rem, 4vw, 4.1rem);
            line-height: 0.95;
            font-family: "Georgia", "Times New Roman", serif;
          }}
          .hero p {{
            max-width: 720px;
            margin: 0;
            color: rgba(248, 244, 239, 0.82);
            font-size: 1.05rem;
          }}
          .hero-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 14px;
            margin-top: 26px;
          }}
          .stat {{
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 20px;
            padding: 18px;
          }}
          .stat-label {{
            color: rgba(248, 244, 239, 0.72);
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
          }}
          .stat-value {{
            margin-top: 8px;
            font-size: 1.8rem;
            font-weight: 700;
          }}
          .grid {{
            display: grid;
            grid-template-columns: 1.1fr 0.9fr;
            gap: 18px;
            margin-top: 18px;
          }}
          .card {{
            background: var(--paper);
            border: 1px solid rgba(255, 255, 255, 0.65);
            border-radius: 24px;
            padding: 22px;
            box-shadow: var(--shadow);
          }}
          .card h2 {{
            margin: 0 0 18px;
            font-size: 1.45rem;
            font-family: "Georgia", "Times New Roman", serif;
          }}
          .subtle {{
            color: var(--muted);
            margin-top: -8px;
            margin-bottom: 18px;
          }}
          .segments {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 14px;
          }}
          .segment-card {{
            background: linear-gradient(180deg, rgba(255, 255, 255, 0.78), rgba(255, 255, 255, 0.54));
            border: 1px solid var(--line);
            border-radius: 20px;
            padding: 18px;
          }}
          .segment-label {{
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--muted);
          }}
          .segment-count {{
            font-size: 2rem;
            font-weight: 700;
            margin: 8px 0 4px;
          }}
          .segment-share {{
            color: var(--muted);
            font-size: 0.95rem;
          }}
          .meter {{
            height: 10px;
            background: rgba(20, 32, 42, 0.08);
            border-radius: 999px;
            overflow: hidden;
            margin-top: 14px;
          }}
          .meter span {{
            display: block;
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, var(--accent), #f0b067);
          }}
          table {{
            width: 100%;
            border-collapse: collapse;
          }}
          th, td {{
            padding: 14px 12px;
            text-align: left;
            border-bottom: 1px solid var(--line);
          }}
          th {{
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--muted);
          }}
          .winner-chip {{
            display: inline-flex;
            margin-left: 10px;
            padding: 4px 10px;
            border-radius: 999px;
            background: rgba(23, 107, 104, 0.12);
            color: var(--teal);
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
          }}
          .signals {{
            display: grid;
            gap: 14px;
          }}
          .signal-row {{
            padding: 16px 18px;
            border-radius: 18px;
            background: linear-gradient(180deg, rgba(23, 107, 104, 0.08), rgba(255, 255, 255, 0.58));
            border: 1px solid rgba(23, 107, 104, 0.12);
          }}
          .signal-copy {{
            display: flex;
            justify-content: space-between;
            gap: 12px;
            margin-bottom: 10px;
          }}
          .signal-copy span {{
            color: var(--muted);
          }}
          .signal-bar {{
            height: 12px;
            background: rgba(20, 32, 42, 0.08);
            border-radius: 999px;
            overflow: hidden;
          }}
          .signal-bar span {{
            display: block;
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, var(--teal), #5fc2be);
          }}
          @media (max-width: 900px) {{
            .hero-grid,
            .grid,
            .segments {{
              grid-template-columns: 1fr;
            }}
            .shell {{
              width: min(100vw - 20px, 1180px);
              margin-top: 10px;
            }}
            .hero,
            .card {{
              padding: 20px;
            }}
            .signal-copy {{
              flex-direction: column;
            }}
          }}
        </style>
      </head>
      <body>
        <main class="shell">
          <section class="hero">
            <div class="eyebrow">Retention AI System</div>
            <h1>Customer Churn<br/>Command Center</h1>
            <p>
              A portfolio-ready churn product that compares candidate models, highlights segment risk, and turns model output into customer success action.
            </p>
            <div class="hero-grid">
              <article class="stat">
                <div class="stat-label">Accounts scored</div>
                <div class="stat-value">{snapshot['dataset_size']}</div>
              </article>
              <article class="stat">
                <div class="stat-label">Churn rate</div>
                <div class="stat-value">{churn_rate_pct:.1f}%</div>
              </article>
              <article class="stat">
                <div class="stat-label">Held-out ROC-AUC</div>
                <div class="stat-value">{snapshot['final_metrics']['roc_auc']:.4f}</div>
              </article>
              <article class="stat">
                <div class="stat-label">Winning model</div>
                <div class="stat-value">{escape(best_model_name.replace('_', ' ').title())}</div>
              </article>
            </div>
          </section>
          <section class="grid">
            <article class="card">
              <h2>Risk Segments</h2>
              <p class="subtle">Distribution of the current book of business across low-to-critical churn risk bands.</p>
              <div class="segments">{segment_cards}</div>
            </article>
            <article class="card">
              <h2>Highest-Leverage Signals</h2>
              <p class="subtle">Top drivers the business team should watch when retention pressure rises.</p>
              <div class="signals">{importance_rows}</div>
            </article>
          </section>
          <section class="card">
            <h2>Candidate Model Scoreboard</h2>
            <p class="subtle">Comparing predictive lift, classification quality, and calibration across the shortlisted models.</p>
            <table>
              <thead>
                <tr><th>Model</th><th>ROC-AUC</th><th>F1</th><th>Precision</th><th>Brier Score</th></tr>
              </thead>
              <tbody>{candidate_rows}</tbody>
            </table>
          </section>
        </main>
      </body>
    </html>
    """
