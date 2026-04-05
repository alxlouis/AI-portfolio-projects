from __future__ import annotations

import re

from policy_rag_assistant.ingestion import Chunk
from policy_rag_assistant.retrieval import RetrievalResult, load_index, retrieve


TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9']+")
SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text) if len(token) > 2]


def split_sentences(text: str) -> list[str]:
    return [sentence.strip() for sentence in SENTENCE_PATTERN.split(text) if sentence.strip()]


def sentence_overlap_score(question: str, sentence: str) -> float:
    question_tokens = set(tokenize(question))
    sentence_tokens = set(tokenize(sentence))
    if not question_tokens or not sentence_tokens:
        return 0.0
    return len(question_tokens & sentence_tokens) / len(question_tokens)


def _rank_sentences(question: str, results: list[RetrievalResult]) -> list[dict[str, object]]:
    candidates: list[dict[str, object]] = []
    for result in results:
        sentences = split_sentences(result.chunk.text)
        for sentence in sentences:
            lexical_score = sentence_overlap_score(question, sentence)
            combined_score = (0.65 * lexical_score) + (0.35 * float(result.score))
            candidates.append(
                {
                    "sentence": sentence,
                    "score": round(combined_score, 4),
                    "chunk": result.chunk,
                    "retrieval_score": float(result.score),
                }
            )
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates


def _compose_answer(question: str, results: list[RetrievalResult], include_citations: bool) -> dict[str, object]:
    ranked_sentences = _rank_sentences(question, results)
    if not ranked_sentences:
        return {
            "answer": "I could not find a grounded answer in the available policy corpus.",
            "citations": [],
            "grounding_score": 0.0,
            "retrieved_chunks": len(results),
        }

    answer_sentences: list[str] = []
    citations: list[dict[str, str]] = []
    seen_chunks: set[str] = set()
    grounding_components: list[float] = []

    for item in ranked_sentences:
        chunk = item["chunk"]
        sentence = str(item["sentence"])
        if sentence in answer_sentences:
            continue
        answer_sentences.append(sentence)
        grounding_components.append(float(item["retrieval_score"]))
        if include_citations and chunk.chunk_id not in seen_chunks:
            citations.append(
                {
                    "document": chunk.document,
                    "section": chunk.section,
                    "chunk_id": chunk.chunk_id,
                }
            )
            seen_chunks.add(chunk.chunk_id)
        if len(answer_sentences) >= 2:
            break

    grounding_score = 0.0
    if grounding_components:
        grounding_score = round(sum(grounding_components) / len(grounding_components), 4)

    return {
        "answer": " ".join(answer_sentences),
        "citations": citations,
        "grounding_score": grounding_score,
        "retrieved_chunks": len(results),
    }


def answer_prompt_only(
    question: str,
    force_rebuild: bool = False,
    persist: bool = True,
) -> dict[str, object]:
    bundle = load_index(force_rebuild=force_rebuild, persist=persist)
    all_results = [
        RetrievalResult(chunk=chunk, score=0.0)
        for chunk in bundle["chunks"]
    ]
    response = _compose_answer(question, all_results, include_citations=False)
    response["grounding_score"] = 0.0
    return response


def answer_with_rag(
    question: str,
    top_k: int = 4,
    force_rebuild: bool = False,
    persist: bool = True,
) -> dict[str, object]:
    results = retrieve(question, top_k=top_k, force_rebuild=force_rebuild, persist=persist)
    return _compose_answer(question, results, include_citations=True)
