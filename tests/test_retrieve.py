import numpy as np
import pytest

from lastrag.cache import Cache
from lastrag.retrieve import Retriever, RetrieverConfig, neighbour_ids, top_sources


def test_reranker_requires_dense_method():
    with pytest.raises(ValueError):
        RetrieverConfig(method="bm25", reranker="bge")
    with pytest.raises(ValueError):
        RetrieverConfig(method="rrf", reranker="minilm")


def test_reranker_on_dense_is_allowed():
    assert RetrieverConfig(reranker="bge").name == "dense|section|html+bge"


URLS = {"a": "https://x/a", "b": "https://x/b"}


def row(chunk_id: str, distance: float) -> dict:
    article_id = chunk_id.split(":")[0]
    return {
        "chunk_id": chunk_id,
        "article_id": article_id,
        "title": f"Title {article_id}",
        "text": f"text of {chunk_id}",
        "_distance": distance,
    }


def test_sources_keep_the_first_chunk_of_each_article_in_order():
    rows = [row("b:2", 0.1), row("a:0", 0.2), row("b:0", 0.3)]
    sources = top_sources(rows, URLS)
    assert [s.chunk_id for s in sources] == ["b:2", "a:0"]
    assert [s.id for s in sources] == ["S1", "S2"]
    assert sources[0].url == "https://x/b"


def test_source_score_is_the_cosine_similarity():
    assert top_sources([row("a:0", 0.25)], URLS)[0].score == pytest.approx(0.75)


def test_no_more_than_n_sources():
    rows = [row(f"{i}:0", 0.1) for i in range(8)]
    urls = {str(i): "" for i in range(8)}
    sources = top_sources(rows, urls, n=5)
    assert [s.id for s in sources] == ["S1", "S2", "S3", "S4", "S5"]


class FakeRetriever(Retriever):
    """Real Retriever logic over hand-written search results."""

    urls = URLS

    def _dense_rows(self, query, limit, vector=None):
        self.searches = getattr(self, "searches", 0) + 1
        return [row("a:0", 0.2), row("a:1", 0.3), row("b:0", 0.4)]

    def _bm25_rows(self, query):
        rows = [row("b:7", 0), row("c:1", 0)]
        for r in rows:
            del r["_distance"]
        return rows

    def _texts(self, chunk_ids):
        """Every article here has sections 0 to 7."""
        return {c: f"text of {c}" for c in chunk_ids if int(c.split(":")[1]) < 8}

    def _distances(self, chunk_ids, vector):
        return dict.fromkeys(chunk_ids, 0.6)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    vector = np.ones(3, dtype=np.float32)
    monkeypatch.setattr("lastrag.embed.embed_queries", lambda queries: vector[None])
    monkeypatch.setitem(URLS, "c", "https://x/c")
    return Cache(tmp_path / "test.sqlite")


def test_second_lookup_is_served_from_cache(cache):
    retriever = FakeRetriever(RetrieverConfig())
    first, best, traces = retriever.sources("q", cache)
    assert best == pytest.approx(0.8)
    assert [(t.stage, t.cache_hit) for t in traces] == [
        ("embed", False),
        ("retrieve", False),
    ]
    second, best_again, traces = retriever.sources("q", cache)
    assert (second, best_again) == (first, best)
    assert [t.cache_hit for t in traces] == [True, True]
    assert retriever.searches == 1


def test_bm25_sources_are_not_served_from_the_dense_cache(cache):
    FakeRetriever(RetrieverConfig()).sources("q", cache)
    sources, best, _ = FakeRetriever(RetrieverConfig(method="bm25")).sources("q", cache)
    assert [s.chunk_id for s in sources] == ["b:7", "c:1"]
    assert best == pytest.approx(0.8)  # the gate score stays the dense one
    assert sources[0].score == pytest.approx(0.4)


def test_rrf_sources_follow_the_fused_article_order(cache):
    retriever = FakeRetriever(RetrieverConfig(method="rrf"))
    sources, _, _ = retriever.sources("q", cache)
    assert [s.article_id for s in sources] == retriever.search("q")
    assert sources[0].chunk_id == "b:0"  # b is in both lists; dense picks its chunk


def test_without_a_cache_every_lookup_searches(cache):
    retriever = FakeRetriever(RetrieverConfig())
    retriever.sources("q", None)
    _, _, traces = retriever.sources("q", None)
    assert [t.cache_hit for t in traces] == [False, False]
    assert retriever.searches == 2


def test_neighbours_are_the_sections_either_side():
    assert neighbour_ids("a:3") == ["a:2", "a:3", "a:4"]


def test_first_section_has_no_section_before_it():
    assert neighbour_ids("a:0") == ["a:0", "a:1"]


def test_sources_carry_the_neighbouring_sections_in_reading_order(cache):
    sources, _, _ = FakeRetriever(RetrieverConfig(method="bm25")).sources("q", cache)
    # b:7 is the last section of its article
    assert sources[0].text == "text of b:6\n\ntext of b:7"
    assert sources[1].text == "text of c:0\n\ntext of c:1\n\ntext of c:2"
    assert sources[0].chunk_id == "b:7"  # still names the section that matched
