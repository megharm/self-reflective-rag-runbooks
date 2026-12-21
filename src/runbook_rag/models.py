from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    text: str
    source: str


class Relevance(BaseModel):
    relevant: bool = Field(description="True if the passage helps answer the question")


class GroundingCheck(BaseModel):
    grounded: bool = Field(description="Every claim in the answer is supported by the passages")
    answers_question: bool = Field(description="The answer addresses the question")


class Rewrite(BaseModel):
    query: str


class RAGState(BaseModel):
    question: str
    query: str = ""
    max_rewrites: int = 2
    max_generations: int = 2
    rewrites: int = 0
    generations: int = 0
    retrieved: list[Chunk] = Field(default_factory=list)
    relevant: list[Chunk] = Field(default_factory=list)
    answer: Optional[str] = None
    grounded: Optional[bool] = None
    sources: list[str] = Field(default_factory=list)
    trace: list[str] = Field(default_factory=list)
