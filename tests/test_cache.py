import numpy as np
import pytest

from lastrag.cache import Cache, make_key, normalise_question


@pytest.fixture
def cache(tmp_path):
    return Cache(tmp_path / "test.sqlite")


def test_value_survives_a_round_trip(cache):
    value = {"text": "Click Save", "tokens": [1, 2]}
    cache.put("llm", "k", value)
    assert cache.get("llm", "k") == value


def test_missing_key_returns_none(cache):
    assert cache.get("llm", "nope") is None


def test_putting_a_key_twice_keeps_the_newest_value(cache):
    cache.put("llm", "k", 1)
    cache.put("llm", "k", 2)
    assert cache.get("llm", "k") == 2


def test_clearing_one_namespace_leaves_the_others(cache):
    cache.put("llm", "k", 1)
    cache.put("answer", "k", 2)
    cache.clear("llm")
    assert cache.get("llm", "k") is None
    assert cache.get("answer", "k") == 2


def test_clear_without_a_namespace_empties_everything(cache):
    cache.put("llm", "k", 1)
    cache.put("answer", "k", 2)
    cache.clear()
    assert cache.get("llm", "k") is None
    assert cache.get("answer", "k") is None


def test_unknown_namespace_raises(cache):
    with pytest.raises(ValueError):
        cache.get("nope", "k")
    with pytest.raises(ValueError):
        cache.put("nope", "k", 1)
    with pytest.raises(ValueError):
        cache.clear("nope")


def test_stats_count_rows_hits_and_misses(cache):
    cache.put("llm", "k", 1)
    cache.get("llm", "k")
    cache.get("llm", "other")
    assert cache.stats()["llm"] == {"rows": 1, "hits": 1, "misses": 1}
    assert cache.stats()["answer"] == {"rows": 0, "hits": 0, "misses": 0}


def test_values_are_still_there_after_reopening_the_file(tmp_path):
    path = tmp_path / "sub" / "test.sqlite"
    first = Cache(path)
    first.put("answer", "k", "kept")
    first.close()
    assert Cache(path).get("answer", "k") == "kept"


def test_vector_round_trip_is_exact(cache):
    vector = np.array([0.1, -2.5, 3e-8], dtype=np.float32)
    cache.put_vector("query_embedding", "k", vector)
    loaded = cache.get_vector("query_embedding", "k")
    assert loaded.dtype == np.float32
    assert np.array_equal(loaded, vector)
    assert cache.get_vector("query_embedding", "other") is None


def test_questions_that_differ_only_in_case_and_spacing_are_the_same():
    a = normalise_question("  How do I  connect a Domain? ")
    assert a == normalise_question("how do i connect a domain")


def test_same_question_with_another_retriever_gets_another_key():
    dense = make_key("dense|section|html", "q")
    assert dense != make_key("bm25|section|html", "q")


def test_key_depends_on_where_the_parts_are_split():
    assert make_key("ab", "c") != make_key("a", "bc")
