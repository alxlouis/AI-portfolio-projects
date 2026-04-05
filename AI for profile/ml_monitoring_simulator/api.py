from __future__ import annotations

from html import escape

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from ml_monitoring_simulator.simulator import load_report, run_simulation


app = FastAPI(
    title="ML Monitoring and Retraining Simulator",
    description="Track drift, decay, and retraining triggers for a time-based churn model.",
)


@app.on_event("startup")
def startup_event() -> None:
    load_report()


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "ML Monitoring and Retraining Simulator",
        "dashboard": "/dashboard",
        "report": "/report",
    }


@app.get("/report")
def report() -> dict[str, object]:
    return load_report()


@app.post("/simulate")
def simulate() -> dict[str, object]:
    return run_simulation()


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard() -> str:
    report = load_report()
    max_psi = max((row["max_psi"] for row in report["monthly_rows"]), default=1.0)

    monthly_rows = "".join(
        (
            "<tr>"
            f"<td><strong>Month {row['month']}</strong></td>"
            "<td>"
            f"<div class='metric-value'>{row['roc_auc']:.4f}</div>"
            f"<div class='mini-bar'><span style='width:{row['roc_auc'] * 100:.1f}%'></span></div>"
            "</td>"
            "<td>"
            f"<div class='metric-value'>{row['f1']:.4f}</div>"
            f"<div class='mini-bar accent'><span style='width:{row['f1'] * 100:.1f}%'></span></div>"
            "</td>"
            "<td>"
            f"<div class='metric-value'>{row['max_psi']:.4f}</div>"
            f"<div class='mini-bar danger'><span style='width:{(row['max_psi'] / max_psi) * 100:.1f}%'></span></div>"
            "</td>"
            "</tr>"
        )
        for row in report["monthly_rows"]
    )
    alert_rows = "".join(
        (
            "<article class='alert-card'>"
            f"<div class='alert-month'>Month {alert['month']}</div>"
            f"<p>{escape('; '.join(alert['reasons']))}</p>"
            "</article>"
        )
        for alert in report["alerts"]
    ) or "<article class='alert-card'><div class='alert-month'>Healthy</div><p>No active alerts.</p></article>"

    comparison_html = "<p class='subtle'>No retraining was triggered.</p>"
    if report["holdout_comparison"]:
        comparison = report["holdout_comparison"]
        comparison_html = (
            "<div class='comparison-grid'>"
            "<article class='compare-card'>"
            "<span>Baseline ROC-AUC</span>"
            f"<strong>{comparison['baseline_metrics']['roc_auc']:.4f}</strong>"
            "</article>"
            "<article class='compare-card'>"
            "<span>Retrained ROC-AUC</span>"
            f"<strong>{comparison['retrained_metrics']['roc_auc']:.4f}</strong>"
            "</article>"
            "<article class='compare-card lift'>"
            "<span>ROC-AUC delta</span>"
            f"<strong>{comparison['delta_roc_auc']:+.4f}</strong>"
            "</article>"
            "<article class='compare-card'>"
            "<span>Baseline F1</span>"
            f"<strong>{comparison['baseline_metrics']['f1']:.4f}</strong>"
            "</article>"
            "<article class='compare-card'>"
            "<span>Retrained F1</span>"
            f"<strong>{comparison['retrained_metrics']['f1']:.4f}</strong>"
            "</article>"
            "<article class='compare-card lift'>"
            "<span>F1 delta</span>"
            f"<strong>{comparison['delta_f1']:+.4f}</strong>"
            "</article>"
            "</div>"
        )

    return f"""
    <html>
      <head>
        <title>Monitoring Dashboard</title>
        <style>
          :root {{
            --panel: rgba(255, 255, 255, 0.86);
            --ink: #142034;
            --muted: #64728b;
            --blue: #3763ff;
            --amber: #d7832b;
            --danger: #d9534f;
            --line: rgba(20, 32, 52, 0.1);
            --shadow: 0 24px 60px rgba(27, 39, 64, 0.12);
          }}
          * {{ box-sizing: border-box; }}
          body {{
            margin: 0;
            color: var(--ink);
            font-family: "Aptos", "Verdana", sans-serif;
            background:
              radial-gradient(circle at 12% 10%, rgba(55, 99, 255, 0.15), transparent 22%),
              radial-gradient(circle at 88% 12%, rgba(215, 131, 43, 0.14), transparent 18%),
              linear-gradient(180deg, #eff3fb 0%, #e9eef9 100%);
          }}
          .shell {{
            width: min(1180px, calc(100vw - 32px));
            margin: 24px auto 42px;
          }}
          .hero {{
            background: linear-gradient(135deg, #131d31 0%, #1d3760 60%, #214a7f 100%);
            color: #f4f7fb;
            border-radius: 30px;
            padding: 34px;
            box-shadow: var(--shadow);
            position: relative;
            overflow: hidden;
          }}
          .hero::after {{
            content: "";
            position: absolute;
            inset: auto -110px -120px auto;
            width: 330px;
            height: 330px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(215, 131, 43, 0.3), transparent 70%);
          }}
          .eyebrow {{
            display: inline-flex;
            padding: 8px 12px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.1);
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 0.12em;
          }}
          h1 {{
            margin: 18px 0 12px;
            font-size: clamp(2.2rem, 4vw, 4.1rem);
            line-height: 0.95;
            font-family: "Georgia", "Times New Roman", serif;
          }}
          .hero-copy {{
            max-width: 760px;
            color: rgba(244, 247, 251, 0.82);
            font-size: 1.04rem;
          }}
          .stats {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 14px;
            margin-top: 28px;
          }}
          .stat {{
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 20px;
            padding: 18px;
          }}
          .stat span {{
            display: block;
            color: rgba(244, 247, 251, 0.72);
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
          }}
          .stat strong {{
            display: block;
            margin-top: 8px;
            font-size: 1.85rem;
          }}
          .grid {{
            display: grid;
            grid-template-columns: 1.15fr 0.85fr;
            gap: 18px;
            margin-top: 18px;
          }}
          .card {{
            background: var(--panel);
            border: 1px solid rgba(255, 255, 255, 0.74);
            border-radius: 24px;
            padding: 22px;
            box-shadow: var(--shadow);
          }}
          .card h2 {{
            margin: 0 0 10px;
            font-size: 1.45rem;
            font-family: "Georgia", "Times New Roman", serif;
          }}
          .subtle {{
            margin: 0;
            color: var(--muted);
          }}
          table {{
            width: 100%;
            border-collapse: collapse;
          }}
          th, td {{
            padding: 14px 12px;
            text-align: left;
            border-bottom: 1px solid var(--line);
            vertical-align: top;
          }}
          th {{
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--muted);
          }}
          .metric-value {{
            font-weight: 700;
            margin-bottom: 8px;
          }}
          .mini-bar {{
            height: 10px;
            background: rgba(20, 32, 52, 0.08);
            border-radius: 999px;
            overflow: hidden;
          }}
          .mini-bar span {{
            display: block;
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, var(--blue), #80a4ff);
          }}
          .mini-bar.accent span {{
            background: linear-gradient(90deg, var(--amber), #f0ba76);
          }}
          .mini-bar.danger span {{
            background: linear-gradient(90deg, var(--danger), #ff9d8a);
          }}
          .alerts {{
            display: grid;
            gap: 14px;
          }}
          .alert-card {{
            border-radius: 20px;
            padding: 16px 18px;
            background: linear-gradient(180deg, rgba(255, 255, 255, 0.76), rgba(217, 83, 79, 0.08));
            border: 1px solid rgba(217, 83, 79, 0.16);
          }}
          .alert-card p {{
            margin: 8px 0 0;
            color: var(--muted);
          }}
          .alert-month {{
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-size: 0.76rem;
            color: var(--danger);
          }}
          .comparison-grid {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 14px;
          }}
          .compare-card {{
            border-radius: 20px;
            padding: 18px;
            background: linear-gradient(180deg, rgba(255, 255, 255, 0.8), rgba(55, 99, 255, 0.06));
            border: 1px solid var(--line);
          }}
          .compare-card span {{
            display: block;
            color: var(--muted);
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-size: 0.76rem;
          }}
          .compare-card strong {{
            display: block;
            margin-top: 8px;
            font-size: 1.55rem;
          }}
          .compare-card.lift {{
            background: linear-gradient(180deg, rgba(255, 255, 255, 0.82), rgba(55, 99, 255, 0.12));
          }}
          @media (max-width: 900px) {{
            .stats,
            .grid,
            .comparison-grid {{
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
          }}
        </style>
      </head>
      <body>
        <main class="shell">
          <section class="hero">
            <div class="eyebrow">MLOps Simulation</div>
            <h1>Model Drift<br/>Operations Board</h1>
            <p class="hero-copy">
              A compact operations view of distribution shift, performance decay, and retraining impact across time-based cohorts.
            </p>
            <div class="stats">
              <article class="stat"><span>Decision threshold</span><strong>{report['decision_threshold']:.2f}</strong></article>
              <article class="stat"><span>Reference ROC-AUC</span><strong>{report['reference_metrics']['roc_auc']:.4f}</strong></article>
              <article class="stat"><span>Open alerts</span><strong>{len(report['alerts'])}</strong></article>
              <article class="stat"><span>Retraining</span><strong>{'Triggered' if report['retraining_triggered'] else 'Stable'}</strong></article>
            </div>
          </section>
          <section class="grid">
            <article class="card">
              <h2>Monthly Monitoring</h2>
              <p class="subtle">Tracking performance and PSI escalation as the production cohorts drift away from the reference period.</p>
              <table>
                <thead>
                  <tr><th>Window</th><th>ROC-AUC</th><th>F1</th><th>Max PSI</th></tr>
                </thead>
                <tbody>{monthly_rows}</tbody>
              </table>
            </article>
            <article class="card">
              <h2>Alert Stream</h2>
              <p class="subtle">Each alert explains why the simulator would escalate monitoring or prepare a retraining job.</p>
              <div class="alerts">{alert_rows}</div>
            </article>
          </section>
          <section class="card">
            <h2>Holdout Comparison After Retraining</h2>
            <p class="subtle">Comparing the original model against the retrained candidate on the final holdout window.</p>
            {comparison_html}
          </section>
        </main>
      </body>
    </html>
    """
