"""Retrievers: query in, ranked article ids out."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from typing import Literal

import numpy as np

from .cache import Cache, make_key
from .chunking import Chunker
from .data import TextSource, load_urls
from .embed import embed_queries, embed_query
from .index import open_table
from .rerank import rerank
from .schema import Source, StageTrace

Method = Literal["bm25", "dense", "rrf"]
METHODS: tuple[Method, ...] = ("bm25", "dense", "rrf")

FETCH_CHUNKS = (
    200  # enough chunks to fill the top 20 articles even when several share one
)
RERANK_CANDIDATES = 30  # chunks the cross-encoder reads ("fetch 20-25, keep 5-10")
SOURCES = 5  # articles given to the LLM; matches the measured recall@5
NEIGHBOURS = 1  # sections added on each side of the best one; steps often sit there
CHUNK_COLUMNS = ["chunk_id", "article_id", "title", "text"]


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

    @cached_property
    def urls(self) -> dict[str, str]:
        return load_urls()

    def sources(
        self, query: str, cache: Cache | None
    ) -> tuple[list[Source], float, list[StageTrace]]:
        """The labelled sources, the best dense similarity, and the stage timings."""
        start = time.perf_counter()
        vector, embed_hit = embed_query(query, cache)
        embed_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        key = make_key(self.config.name, f"neighbours={NEIGHBOURS}", query)
        found = cache.get("retrieval", key) if cache else None
        retrieve_hit = found is not None
        if found is None:
            sources, best = self._find_sources(query, vector)
            found = {"sources": [asdict(s) for s in sources], "best": best}
            if cache:
                cache.put("retrieval", key, found)
        retrieve_ms = (time.perf_counter() - start) * 1000

        traces = [
            StageTrace("embed", embed_ms, embed_hit),
            StageTrace("retrieve", retrieve_ms, retrieve_hit),
        ]
        return [Source(**s) for s in found["sources"]], found["best"], traces

    def _find_sources(
        self, query: str, vector: np.ndarray
    ) -> tuple[list[Source], float]:
        dense = self._dense_rows(query, FETCH_CHUNKS, vector)
        best = 1 - dense[0]["_distance"]
        rows = _best_chunks(self._rank_rows(query, dense))[:SOURCES]

        # keyword hits come without a cosine distance
        missing = [r["chunk_id"] for r in rows if "_distance" not in r]
        if missing:
            distances = self._distances(missing, vector)
            for r in rows:
                r.setdefault("_distance", distances.get(r["chunk_id"]))
        return self._with_neighbours(top_sources(rows, self.urls)), best

    def _with_neighbours(self, sources: list[Source]) -> list[Source]:
        """The same sources, each with the sections around its best one added."""
        wanted = []
        for source in sources:
            wanted += neighbour_ids(source.chunk_id)
        texts = self._texts(wanted)

        widened = []
        for source in sources:
            sections = []
            for chunk_id in neighbour_ids(source.chunk_id):
                if chunk_id in texts:  # the article may end before it
                    sections.append(texts[chunk_id])
            widened.append(replace(source, text="\n\n".join(sections)))
        return widened

    def _texts(self, chunk_ids: list[str]) -> dict[str, str]:
        """The text of each of these chunks that exists."""
        rows = (
            self.table.search()
            .where(_id_filter(chunk_ids))
            .limit(len(chunk_ids))
            .select(["chunk_id", "text"])
            .to_list()
        )
        return {r["chunk_id"]: r["text"] for r in rows}

    def _rank_rows(self, query: str, dense: list[dict]) -> list[dict]:
        """Chunk rows in the same article order that search() gives."""
        if self.config.reranker != "off":
            top = rerank(self.config.reranker, query, dense[:RERANK_CANDIDATES])
            return top + dense
        if self.config.method == "dense":
            return dense
        keyword = self._bm25_rows(query)
        if self.config.method == "bm25":
            return keyword
        order = rrf([_articles(keyword), _articles(dense)])
        by_article = {}
        for r in _best_chunks(dense + keyword):
            by_article[r["article_id"]] = r
        return [by_article[article_id] for article_id in order]

    def _distances(self, chunk_ids: list[str], vector: np.ndarray) -> dict[str, float]:
        """Cosine distance from the query vector to each of these chunks."""
        rows = (
            self.table.search(vector, vector_column_name="vector")
            .distance_type("cosine")
            .where(_id_filter(chunk_ids), prefilter=True)
            .limit(len(chunk_ids))
            .select(["chunk_id", "_distance"])
            .to_list()
        )
        return {r["chunk_id"]: r["_distance"] for r in rows}

    def _filter(self, search):
        """Apply the article_type filter before ranking, so top-k is not wasted."""
        if self.config.no_requests:
            return search.where("article_type != 'feature_request'", prefilter=True)
        return search

    def _dense(self, query: str) -> list[str]:
        return _articles(self._dense_rows(query, FETCH_CHUNKS))

    def _dense_rows(
        self, query: str, limit: int, vector: np.ndarray | None = None
    ) -> list[dict]:
        q = embed_queries([query])[0] if vector is None else vector
        return (
            self._filter(self.table.search(q, vector_column_name="vector"))
            .distance_type("cosine")
            .limit(limit)
            .select([*CHUNK_COLUMNS, "_distance"])
            .to_list()
        )

    def _bm25(self, query: str) -> list[str]:
        return _articles(self._bm25_rows(query))

    def _bm25_rows(self, query: str) -> list[dict]:
        return (
            self._filter(
                self.table.search(query, query_type="fts", fts_columns="search_text")
            )
            .limit(FETCH_CHUNKS)
            .select([*CHUNK_COLUMNS, "_score"])
            .to_list()
        )


def _id_filter(chunk_ids: list[str]) -> str:
    ids = ", ".join(f"'{chunk_id}'" for chunk_id in chunk_ids)
    return f"chunk_id IN ({ids})"


def neighbour_ids(chunk_id: str) -> list[str]:
    """The chunk and the ones around it in reading order; the last may not exist."""
    article_id, number = chunk_id.rsplit(":", 1)
    first = max(0, int(number) - NEIGHBOURS)
    last = int(number) + NEIGHBOURS
    return [f"{article_id}:{n}" for n in range(first, last + 1)]


def _articles(rows: list[dict]) -> list[str]:
    """Ranked chunks -> ranked article ids (an article keeps its best chunk's rank)."""
    return list(dict.fromkeys(r["article_id"] for r in rows))


def _best_chunks(rows: list[dict]) -> list[dict]:
    """The first (best ranked) row of each article, order kept."""
    best = {}
    for r in rows:
        best.setdefault(r["article_id"], r)
    return list(best.values())


def top_sources(
    rows: list[dict], urls: dict[str, str], n: int = SOURCES
) -> list[Source]:
    """The best chunk of each of the first n articles, labelled S1, S2, ..."""
    sources = []
    for i, r in enumerate(_best_chunks(rows)[:n], start=1):
        sources.append(
            Source(
                id=f"S{i}",
                chunk_id=r["chunk_id"],
                article_id=r["article_id"],
                title=r["title"],
                url=urls[r["article_id"]],
                text=r["text"],
                score=1 - r["_distance"],
            )
        )
    return sources


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion: merge several rankings, best first."""
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, article_id in enumerate(ranking, start=1):
            scores[article_id] += 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)
