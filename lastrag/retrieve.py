"""Retrievers: query in, ranked article ids out."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import cached_property
from typing import Literal

from .chunking import Chunker
from .data import TextSource
from .embed import embed_queries
from .index import open_table
from .rerank import rerank

Method = Literal["bm25", "dense", "rrf"]
METHODS: tuple[Method, ...] = ("bm25", "dense", "rrf")

FETCH_CHUNKS = (
    200  # enough chunks to fill the top 20 articles even when several share one
)
RERANK_CANDIDATES = 30  # chunks the cross-encoder reads ("fetch 20-25, keep 5-10")


@dataclass(frozen=True)
class RetrieverConfig:
    method: Method = "dense"
    chunker: Chunker = "section"
    source: TextSource = "html"
    reranker: str = "off"  # "off" or a key of rerank.MODELS
    no_requests: bool = False  # drop feature_request articles before ranking
    contextual: bool = False  # for the LLM based context
    title: bool = True  # False: leave the title out of the embedded / BM25 text

    def __post_init__(self) -> None:
        # search() always reranks dense candidates, so any other method name would lie
        if self.reranker != "off" and self.method != "dense":
            raise ValueError(f"reranker needs method 'dense', got {self.method!r}")

    @property
    def name(self) -> str:
        name = f"{self.method}|{self.chunker}|{self.source}"
        if self.no_requests:
            name += "-noreq"
        if self.contextual:
            name += "-ctx"
        if not self.title:
            name += "-notitle"
        return name if self.reranker == "off" else f"{name}+{self.reranker}"

    def as_dict(self) -> dict:
        return asdict(self)


class Retriever:
    def __init__(self, config: RetrieverConfig):
        self.config = config

    @cached_property
    def table(self):
        return open_table(
            self.config.source,
            self.config.chunker,
            contextual=self.config.contextual,
            title=self.config.title,
        )

    def search(self, query: str) -> list[str]:
        """Article ids, best first."""
        if self.config.reranker != "off":
            # dense finds candidates, the cross-encoder re-sorts them; the rest of
            # the dense ranking follows so the list stays long enough for recall@20
            rows = self._dense_rows(query, RERANK_CANDIDATES)
            top = _articles(rerank(self.config.reranker, query, rows))
            rest = [a for a in self._dense(query) if a not in top]
            return top + rest
        if self.config.method == "dense":
            return self._dense(query)
        if self.config.method == "bm25":
            return self._bm25(query)
        if self.config.method == "rrf":
            return rrf([self._bm25(query), self._dense(query)])
        raise ValueError(f"unknown method: {self.config.method}")

    def _filter(self, search):
        """Apply the article_type filter before ranking, so top-k is not wasted."""
        if self.config.no_requests:
            return search.where("article_type != 'feature_request'", prefilter=True)
        return search

    def _dense(self, query: str) -> list[str]:
        return _articles(self._dense_rows(query, FETCH_CHUNKS))

    def _dense_rows(self, query: str, limit: int) -> list[dict]:
        q = embed_queries([query])[0]
        return (
            self._filter(self.table.search(q, vector_column_name="vector"))
            .distance_type("cosine")
            .limit(limit)
            .select(["article_id", "title", "text"])
            .to_list()
        )

    def _bm25(self, query: str) -> list[str]:
        rows = (
            self._filter(
                self.table.search(query, query_type="fts", fts_columns="search_text")
            )
            .limit(FETCH_CHUNKS)
            .select(["article_id"])
            .to_list()
        )
        return _articles(rows)


def _articles(rows: list[dict]) -> list[str]:
    """Ranked chunks -> ranked article ids (an article keeps its best chunk's rank)."""
    return list(dict.fromkeys(r["article_id"] for r in rows))


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion: merge several rankings, best first."""
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, article_id in enumerate(ranking, start=1):
            scores[article_id] += 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)
