import pytest

from lastrag.bench_cache import NoClient, bench_end_to_end, bench_retrieval
from lastrag.cache import Cache
from lastrag.llm import FLASH_LITE, LLM
from lastrag.schema import StageTrace


class FakeRetriever:
    """100 ms the first time a question is seen, 1 ms once the cache has it."""

    def sources(self, query, cache):
        hit = cache.get("retrieval", query) is not None
        cache.put("retrieval", query, 1)
        ms = 1.0 if hit else 100.0
        return [], 0.9, [StageTrace("embed", ms, hit), StageTrace("retrieve", ms, hit)]


def test_retrieval_is_timed_cold_even_if_the_cache_was_full(tmp_path):
    cache = Cache(tmp_path / "test.sqlite")
    cache.put("retrieval", "q1", 1)
    result = bench_retrieval(FakeRetriever(), ["q1", "q2"], cache)
    assert result["n"] == 2
    assert result["stages"]["embed"]["cold"]["p50"] == 100.0
    assert result["stages"]["embed"]["warm"]["p50"] == 1.0


class FakePipeline:
    def run(self, message, history, config):
        cached = message != "not cached"
        trace = [{"stage": "generate", "ms": 2.0, "cache_hit": cached, "model": "m"}]
        yield "done", {"trace": trace, "totals": {"ms": 2.0}}


def eval_row(question, cache_hit=False):
    trace = [{"stage": "generate", "cache_hit": cache_hit, "model": "m", "ms": 4000.0}]
    return {"question": question, "trace": trace, "totals": {"ms": 4000.0}}


def test_end_to_end_compares_only_questions_with_both_a_cold_and_a_warm_time():
    rows = [eval_row("a"), eval_row("b"), eval_row("c", True), eval_row("not cached")]
    result = bench_end_to_end(FakePipeline(), rows)
    assert result["n"] == 2
    assert (result["cold"]["p50"], result["warm"]["p50"]) == (4000.0, 2.0)


def test_the_benchmark_can_never_reach_the_api():
    with pytest.raises(RuntimeError):
        LLM(NoClient(), attempts=1).complete(FLASH_LITE, "sys", "hi")
