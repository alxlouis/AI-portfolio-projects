from __future__ import annotations

from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):
    question: str = Field(min_length=5)
    top_k: int = Field(default=4, ge=1, le=8)


class Citation(BaseModel):
    document: str
    section: str
    chunk_id: str


class AnswerResponse(BaseModel):
    answer: str
    citations: list[Citation]
    grounding_score: float
    retrieved_chunks: int

