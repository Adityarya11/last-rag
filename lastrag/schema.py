"""The two records passed between pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    id: str  # "S1".."S5", the label the model cites
    chunk_id: str  # the best section
    article_id: str
    title: str
    url: str
    text: str  # the best section with its neighbours
    score: float  # cosine similarity of the best section to the question


@dataclass
class StageTrace:
    stage: str
    ms: float
    cache_hit: bool
    model: str | None = None
    calls: int = 1  # model calls behind this row, when it has a model
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0  # always 0 on the free tier
    paid_equiv_usd: float = 0.0
