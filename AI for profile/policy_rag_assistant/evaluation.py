from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any

from policy_rag_assistant.answering import answer_prompt_only, answer_with_rag
from policy_rag_assistant.retrieval import build_index


ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
EVAL_PATH = ARTIFACT_DIR / "eval_report.json"
QUESTIONS_PATH = Path(__file__).resolve().parent / "data" / "eval" / "questions.json"


def _load_questions() -> list[dict[str, Any]]:
    return json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))


def phrase_recall(answer: str, gold_phrases: list[str]) -> float:
    normalized = answer.lower()
    hits = sum(phrase.lower() in normalized for phrase in gold_phrases)
    return round(hits / max(len(gold_phrases), 1), 4)


def evaluate_system(force_rebuild_index: bool = True) -> dict[str, Any]:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    if force_rebuild_index:
        build_index()

    rows: list[dict[str, Any]] = []
    for item in _load_questions():
        baseline = answer_prompt_only(item["question"])
        rag = answer_with_rag(item["question"], top_k=item.get("top_k", 4))
        rag_documents = {citation["document"] for citation in rag["citations"]}
        gold_documents = set(item["gold_documents"])
        rows.append(
            {
                "question": item["question"],
                "baseline_phrase_recall": phrase_recall(baseline["answer"], item["gold_phrases"]),
                "rag_phrase_recall": phrase_recall(rag["answer"], item["gold_phrases"]),
                "rag_citation_hit": bool(rag_documents & gold_documents),
                "baseline_answer": baseline["answer"],
                "rag_answer": rag["answer"],
                "rag_citations": rag["citations"],
            }
        )

    summary = {
        "questions_evaluated": len(rows),
        "baseline_avg_phrase_recall": round(mean(row["baseline_phrase_recall"] for row in rows), 4),
        "rag_avg_phrase_recall": round(mean(row["rag_phrase_recall"] for row in rows), 4),
        "rag_citation_hit_rate": round(mean(float(row["rag_citation_hit"]) for row in rows), 4),
    }
    report = {"summary": summary, "rows": rows}
    EVAL_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_latest_report() -> dict[str, Any]:
    if EVAL_PATH.exists():
        return json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    return evaluate_system()


def main() -> None:
    report = evaluate_system()
    print(f"Saved RAG evaluation report to: {EVAL_PATH}")
    print(
        "RAG average phrase recall: "
        f"{report['summary']['rag_avg_phrase_recall']}"
    )


if __name__ == "__main__":
    main()

