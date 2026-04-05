from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from policy_rag_assistant.ingestion import Chunk, build_chunk_corpus, chunks_as_dicts


ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
INDEX_PATH = ARTIFACT_DIR / "rag_index.joblib"


@dataclass
class RetrievalResult:
    chunk: Chunk
    score: float


def build_index(persist: bool = True) -> dict[str, Any]:
    chunks = build_chunk_corpus()
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([chunk.text for chunk in chunks])
    bundle = {
        "vectorizer": vectorizer,
        "matrix": matrix,
        "chunks": chunks_as_dicts(chunks),
    }
    if persist:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, INDEX_PATH)
    return bundle


def load_index(force_rebuild: bool = False, persist: bool = True) -> dict[str, Any]:
    if force_rebuild or not INDEX_PATH.exists():
        bundle = build_index(persist=persist)
    else:
        bundle = joblib.load(INDEX_PATH)

    return {
        "vectorizer": bundle["vectorizer"],
        "matrix": bundle["matrix"],
        "chunks": [Chunk(**chunk) for chunk in bundle["chunks"]],
    }


def retrieve(
    question: str,
    top_k: int = 4,
    force_rebuild: bool = False,
    persist: bool = True,
) -> list[RetrievalResult]:
    bundle = load_index(force_rebuild=force_rebuild, persist=persist)
    query_vector = bundle["vectorizer"].transform([question])
    scores = linear_kernel(query_vector, bundle["matrix"]).ravel()
    top_indices = scores.argsort()[::-1][:top_k]
    return [
        RetrievalResult(chunk=bundle["chunks"][index], score=round(float(scores[index]), 4))
        for index in top_indices
    ]
