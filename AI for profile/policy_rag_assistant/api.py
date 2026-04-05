from __future__ import annotations

from html import escape

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from policy_rag_assistant.answering import answer_with_rag
from policy_rag_assistant.evaluation import load_latest_report
from policy_rag_assistant.retrieval import load_index
from policy_rag_assistant.schemas import AnswerResponse, QuestionRequest


app = FastAPI(
    title="Policy RAG Assistant",
    description="Answer policy questions with retrieval-backed citations.",
)


@app.on_event("startup")
def startup_event() -> None:
    load_index()


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "Policy RAG Assistant",
        "ask": "/ask",
        "evaluation": "/evaluation",
    }


@app.post("/ask", response_model=AnswerResponse)
def ask(request: QuestionRequest) -> dict[str, object]:
    return answer_with_rag(request.question, top_k=request.top_k)


@app.get("/evaluation")
def evaluation_report() -> dict[str, object]:
    return load_latest_report()


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard() -> str:
    report = load_latest_report()
    summary = report["summary"]
    rows = report["rows"]
    improved_count = sum(row["rag_phrase_recall"] > row["baseline_phrase_recall"] for row in rows)
    avg_gain = summary["rag_avg_phrase_recall"] - summary["baseline_avg_phrase_recall"]

    question_cards = "".join(
        (
            "<article class='question-card'>"
            f"<div class='question-number'>Question {index}</div>"
            f"<h3>{escape(row['question'])}</h3>"
            "<div class='score-pair'>"
            "<div><span>Baseline</span><strong>"
            f"{row['baseline_phrase_recall']:.2f}</strong></div>"
            "<div><span>RAG</span><strong>"
            f"{row['rag_phrase_recall']:.2f}</strong></div>"
            "</div>"
            "<div class='bar-stack'>"
            f"<div class='bar baseline'><span style='width:{row['baseline_phrase_recall'] * 100:.1f}%'></span></div>"
            f"<div class='bar rag'><span style='width:{row['rag_phrase_recall'] * 100:.1f}%'></span></div>"
            "</div>"
            "<div class='footer-row'>"
            f"<span class='chip {'hit' if row['rag_citation_hit'] else 'miss'}'>Citation {'hit' if row['rag_citation_hit'] else 'miss'}</span>"
            f"<span>{len(row['rag_citations'])} cited chunk(s)</span>"
            "</div>"
            "</article>"
        )
        for index, row in enumerate(rows, start=1)
    )

    return f"""
    <html>
      <head>
        <title>RAG Evaluation Dashboard</title>
        <style>
          :root {{
            --panel: rgba(253, 255, 255, 0.86);
            --ink: #10252b;
            --muted: #5f7278;
            --teal: #107a78;
            --gold: #da8b2d;
            --line: rgba(16, 37, 43, 0.1);
            --shadow: 0 24px 56px rgba(19, 34, 36, 0.12);
          }}
          * {{ box-sizing: border-box; }}
          body {{
            margin: 0;
            color: var(--ink);
            font-family: "Aptos", "Verdana", sans-serif;
            background:
              radial-gradient(circle at 10% 12%, rgba(16, 122, 120, 0.15), transparent 22%),
              radial-gradient(circle at 88% 8%, rgba(218, 139, 45, 0.16), transparent 18%),
              linear-gradient(180deg, #edf4f4 0%, #e6efef 100%);
          }}
          .shell {{
            width: min(1180px, calc(100vw - 32px));
            margin: 24px auto 42px;
          }}
          .hero {{
            background: linear-gradient(135deg, #11272d 0%, #123d44 56%, #1f5f63 100%);
            color: #f4f8f8;
            border-radius: 30px;
            padding: 34px;
            box-shadow: var(--shadow);
            position: relative;
            overflow: hidden;
          }}
          .hero::before {{
            content: "";
            position: absolute;
            inset: -40px auto auto 65%;
            width: 320px;
            height: 320px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(218, 139, 45, 0.25), transparent 68%);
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
            font-size: clamp(2.2rem, 4vw, 4.2rem);
            line-height: 0.95;
            font-family: "Georgia", "Times New Roman", serif;
          }}
          .hero-copy {{
            max-width: 720px;
            color: rgba(244, 248, 248, 0.82);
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
            font-size: 0.82rem;
            color: rgba(244, 248, 248, 0.72);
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
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 18px;
            margin-top: 18px;
          }}
          .card {{
            background: var(--panel);
            border: 1px solid rgba(255, 255, 255, 0.7);
            border-radius: 24px;
            padding: 22px;
            box-shadow: var(--shadow);
          }}
          .card h2 {{
            margin: 0 0 8px;
            font-family: "Georgia", "Times New Roman", serif;
            font-size: 1.45rem;
          }}
          .subtle {{
            color: var(--muted);
            margin: 0;
          }}
          .insight {{
            display: grid;
            gap: 14px;
            margin-top: 20px;
          }}
          .insight-row {{
            display: flex;
            justify-content: space-between;
            gap: 16px;
            padding: 14px 16px;
            border-radius: 18px;
            background: linear-gradient(180deg, rgba(255, 255, 255, 0.72), rgba(16, 122, 120, 0.08));
            border: 1px solid var(--line);
          }}
          .insight-row strong {{
            font-size: 1.15rem;
          }}
          .question-grid {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 16px;
            margin-top: 18px;
          }}
          .question-card {{
            background: linear-gradient(180deg, rgba(255, 255, 255, 0.78), rgba(255, 255, 255, 0.56));
            border-radius: 22px;
            border: 1px solid var(--line);
            padding: 18px;
          }}
          .question-number {{
            color: var(--muted);
            text-transform: uppercase;
            font-size: 0.76rem;
            letter-spacing: 0.1em;
          }}
          .question-card h3 {{
            margin: 10px 0 16px;
            font-size: 1.05rem;
            line-height: 1.35;
          }}
          .score-pair {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 12px;
          }}
          .score-pair span {{
            display: block;
            color: var(--muted);
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
          }}
          .score-pair strong {{
            font-size: 1.45rem;
          }}
          .bar-stack {{
            display: grid;
            gap: 10px;
            margin: 16px 0;
          }}
          .bar {{
            height: 12px;
            background: rgba(16, 37, 43, 0.08);
            border-radius: 999px;
            overflow: hidden;
          }}
          .bar span {{
            display: block;
            height: 100%;
            border-radius: 999px;
          }}
          .bar.baseline span {{
            background: linear-gradient(90deg, var(--gold), #f2c279);
          }}
          .bar.rag span {{
            background: linear-gradient(90deg, var(--teal), #65cbc6);
          }}
          .footer-row {{
            display: flex;
            justify-content: space-between;
            gap: 12px;
            align-items: center;
            color: var(--muted);
            font-size: 0.92rem;
          }}
          .chip {{
            display: inline-flex;
            padding: 6px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
          }}
          .chip.hit {{
            background: rgba(16, 122, 120, 0.14);
            color: var(--teal);
          }}
          .chip.miss {{
            background: rgba(218, 139, 45, 0.16);
            color: #8c5a1d;
          }}
          @media (max-width: 900px) {{
            .stats,
            .grid,
            .question-grid {{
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
            .footer-row,
            .insight-row {{
              flex-direction: column;
              align-items: flex-start;
            }}
          }}
        </style>
      </head>
      <body>
        <main class="shell">
          <section class="hero">
            <div class="eyebrow">Evaluation-First RAG</div>
            <h1>Policy Retrieval<br/>Evidence Board</h1>
            <p class="hero-copy">
              This dashboard compares baseline answering against retrieval-augmented generation with citations, making the quality lift visible instead of relying on vague demos.
            </p>
            <div class="stats">
              <article class="stat"><span>Questions</span><strong>{summary['questions_evaluated']}</strong></article>
              <article class="stat"><span>Baseline recall</span><strong>{summary['baseline_avg_phrase_recall']:.2f}</strong></article>
              <article class="stat"><span>RAG recall</span><strong>{summary['rag_avg_phrase_recall']:.2f}</strong></article>
              <article class="stat"><span>Citation hit rate</span><strong>{summary['rag_citation_hit_rate']:.2f}</strong></article>
            </div>
          </section>
          <section class="grid">
            <article class="card">
              <h2>What Improved</h2>
              <p class="subtle">A compact summary for recruiters or reviewers who want the quality story fast.</p>
              <div class="insight">
                <div class="insight-row"><span>Average recall lift</span><strong>{avg_gain:.2f}</strong></div>
                <div class="insight-row"><span>Questions improved vs baseline</span><strong>{improved_count} / {summary['questions_evaluated']}</strong></div>
                <div class="insight-row"><span>Citation reliability</span><strong>{summary['rag_citation_hit_rate'] * 100:.0f}% hit rate</strong></div>
              </div>
            </article>
            <article class="card">
              <h2>Why It Matters</h2>
              <p class="subtle">This project demonstrates retrieval, chunking, citation grounding, and offline evaluation in one deployable app.</p>
              <div class="insight">
                <div class="insight-row"><span>Corpus</span><strong>University policy docs</strong></div>
                <div class="insight-row"><span>Scoring lens</span><strong>Phrase recall + citation hit</strong></div>
                <div class="insight-row"><span>Interview angle</span><strong>Grounded answers, not chatbot vibes</strong></div>
              </div>
            </article>
          </section>
          <section class="card">
            <h2>Per-Question Evaluation</h2>
            <p class="subtle">Each card shows how retrieval changes answer quality and whether grounding was preserved.</p>
            <div class="question-grid">{question_cards}</div>
          </section>
        </main>
      </body>
    </html>
    """
