import json

import numpy as np
import pytest

from lastrag.cache import Cache
from lastrag.gate import NOT_IN_KB_TEXT
from lastrag.llm import (
    FLASH_LITE,
    HYDROGEN,
    LLMResult,
    MissingKey,
    ModelUnavailable,
    QuotaExhausted,
    RateLimited,
)
from lastrag.pipeline import ChatConfig, Pipeline
from lastrag.schema import Source, StageTrace

THRESHOLD = 0.5
SOURCES = [
    Source("S1", "a:0", "a", "Domains", "u", "Open Settings. Click Domains.", 0.8),
    Source("S2", "b:0", "b", "Billing", "u", "Plans renew every year.", 0.7),
]
ANSWER = "Open Settings first [S1]. Then click on Domains [S1]."


class FakeRetriever:
    def __init__(self, best=0.8):
        self.best = best
        self.queries = []

    def sources(self, query, cache):
        hit = query in self.queries and cache is not None
        self.queries.append(query)
        traces = [StageTrace("embed", 1.0, hit), StageTrace("retrieve", 1.0, hit)]
        return SOURCES, self.best, traces


class FakeStream:
    def __init__(self, model, script):
        self.model = model
        self.script = script
        self.last = None

    def __iter__(self):
        text = ""
        for item in self.script:
            if isinstance(item, Exception):
                raise item
            text += item
            yield item
        self.last = LLMResult(text, self.model, 1000, 100, 0, 900.0, False, 0.002)


class FakeLLM:
    """streams: model -> list of scripts; each script is tokens and errors."""

    def __init__(self, streams=None, rewrite="How do I undo connecting a domain?"):
        self.streams = streams or {HYDROGEN: [[ANSWER]]}
        self.verdicts = [{"i": i, "supported": True} for i in range(9)]
        self.rewrite = rewrite
        self.calls = []

    def stream(self, model, system, prompt, **kwargs):
        self.calls.append(("generate", model))
        return FakeStream(model, self.streams[model].pop(0))

    def complete(self, model, system, prompt, json_schema=None, **kwargs):
        kind = "verify" if json_schema else "rewrite"
        self.calls.append((kind, model))
        if kind == "verify":
            if isinstance(self.verdicts, Exception):
                raise self.verdicts
            text = json.dumps(self.verdicts)
        elif isinstance(self.rewrite, Exception):
            raise self.rewrite
        else:
            text = self.rewrite
        return LLMResult(text, model, 50, 10, 0, 30.0, False, 0.0001)

    def decide(self, question, context):
        return None


class FakeEmbedder:
    def embed_queries(self, texts):
        return np.ones((len(texts), 2), dtype=np.float32)

    embed_passages = embed_queries


@pytest.fixture
def cache(tmp_path):
    return Cache(tmp_path / "test.sqlite")


def make(cache, llm=None, best=0.8):
    retriever = FakeRetriever(best)
    llm = llm or FakeLLM()
    pipeline = Pipeline(lambda config: retriever, llm, cache, FakeEmbedder(), THRESHOLD)
    return pipeline, llm, retriever


def run(pipeline, message="How do I connect a domain?", history=(), **kwargs):
    config = kwargs.pop("config", ChatConfig())
    return list(pipeline.run(message, list(history), config, **kwargs))


def named(events, name):
    return [data for event, data in events if event == name]


def text_of(events):
    return "".join(data["text"] for data in named(events, "token"))


HISTORY = [
    {"role": "user", "text": "How do I connect a domain?"},
    {"role": "assistant", "text": "Open Settings."},
]


def test_normal_answer_sends_events_in_the_agreed_order(cache):
    pipeline, _, _ = make(cache)
    events = run(pipeline)
    order = []
    for name, data in events:
        order.append(f"stage:{data['stage']}" if name == "stage" else name)
    assert order == [
        "stage:embed",
        "stage:retrieve",
        "stage:gate",
        "sources",
        "token",
        "stage:generate",
        "stage:parse",
        "answer",
        "stage:verify",
        "stage:highlight",
        "verify",
        "done",
    ]
    assert text_of(events) == ANSWER
    verdicts = named(events, "verify")[0]["verdicts"]
    assert [v["status"] for v in verdicts] == ["supported", "supported"]
    assert SOURCES[0].text[slice(*verdicts[0]["span"])] == "Open Settings."


def test_totals_add_up_the_trace(cache):
    pipeline, _, _ = make(cache)
    done = named(run(pipeline), "done")[0]
    totals = done["totals"]
    assert totals["llm_calls"] == 2
    assert totals["input_tokens"] == 1050
    assert totals["paid_equiv_usd"] == pytest.approx(0.0021)
    assert totals["ms"] == pytest.approx(sum(t["ms"] for t in done["trace"]))


def test_off_topic_question_is_refused_without_any_llm_call(cache):
    pipeline, llm, _ = make(cache, best=0.2)
    events = run(pipeline)
    answer = named(events, "answer")[0]
    assert (answer["abstained"], answer["reason"]) == (True, "gate")
    assert answer["text"] == NOT_IN_KB_TEXT
    assert llm.calls == []
    assert named(events, "sources") == []
    assert events[-1][0] == "done"


def test_same_question_again_is_all_cache_hits(cache):
    pipeline, llm, _ = make(cache)
    first = run(pipeline)
    calls = len(llm.calls)
    second = run(pipeline)
    assert len(llm.calls) == calls
    assert all(t["cache_hit"] for t in named(second, "done")[0]["trace"])
    assert named(second, "done")[0]["totals"]["paid_equiv_usd"] == 0
    assert text_of(second) == text_of(first)
    assert len(named(second, "token")) > 1  # replayed as a stream, not in one lump
    for name in ("sources", "answer", "verify"):
        # compared as JSON, which is what the browser gets
        assert json.dumps(named(second, name)) == json.dumps(named(first, name))


def test_another_retriever_does_not_reuse_the_answer(cache):
    pipeline, llm, _ = make(cache, FakeLLM({HYDROGEN: [[ANSWER], [ANSWER]]}))
    run(pipeline)
    run(pipeline, config=ChatConfig(method="bm25"))
    assert llm.calls.count(("generate", HYDROGEN)) == 2


def test_cache_off_generates_again(cache):
    pipeline, llm, _ = make(cache, FakeLLM({HYDROGEN: [[ANSWER], [ANSWER]]}))
    run(pipeline)
    events = run(pipeline, config=ChatConfig(use_cache=False))
    assert llm.calls.count(("generate", HYDROGEN)) == 2
    assert not any(t["cache_hit"] for t in named(events, "done")[0]["trace"])


def test_first_message_is_never_rewritten(cache):
    pipeline, llm, _ = make(cache)
    events = run(pipeline)
    assert named(events, "rewrite") == []
    assert ("rewrite", FLASH_LITE) not in llm.calls


def test_follow_up_is_rewritten_once_and_searched_in_its_new_form(cache):
    pipeline, llm, retriever = make(cache)
    events = run(pipeline, "and how do I undo that?", HISTORY)
    assert llm.calls.count(("rewrite", FLASH_LITE)) == 1
    assert named(events, "rewrite") == [{"query": "How do I undo connecting a domain?"}]
    assert retriever.queries == ["How do I undo connecting a domain?"]


def test_failed_rewrite_falls_back_to_the_previous_question_plus_this_one(cache):
    llm = FakeLLM(rewrite=RateLimited("busy"))
    pipeline, _, retriever = make(cache, llm)
    events = run(pipeline, "why?", HISTORY)
    assert retriever.queries == ["How do I connect a domain? why?"]
    assert events[-1][0] == "done"


def test_busy_answer_model_falls_back_to_flash_lite(cache):
    llm = FakeLLM({HYDROGEN: [[RateLimited("busy")]], FLASH_LITE: [[ANSWER]]})
    pipeline, _, _ = make(cache, llm)
    events = run(pipeline)
    generate = next(t for t in named(events, "stage") if t["stage"] == "generate")
    assert generate["model"] == FLASH_LITE
    assert text_of(events) == ANSWER


def test_busy_model_is_skipped_on_the_next_question(cache):
    busy = [ModelUnavailable("busy")]
    llm = FakeLLM({HYDROGEN: [busy], FLASH_LITE: [[ANSWER], [ANSWER]]})
    pipeline, _, _ = make(cache, llm)
    run(pipeline)
    run(pipeline, "How do I cancel my plan?")
    assert llm.calls.count(("generate", HYDROGEN)) == 1


def test_failure_mid_stream_keeps_the_tokens_and_ends_with_an_error(cache):
    llm = FakeLLM(
        {HYDROGEN: [["Open Settings ", RateLimited("busy")]], FLASH_LITE: [[ANSWER]]}
    )
    pipeline, _, _ = make(cache, llm)
    events = run(pipeline)
    assert text_of(events) == "Open Settings "
    assert events[-1][0] == "error"
    assert events[-1][1] == {"stage": "generate", "message": "busy"}
    assert cache.stats()["answer"]["rows"] == 0


def test_eval_mode_never_changes_the_model(cache):
    llm = FakeLLM({HYDROGEN: [[QuotaExhausted("done")]], FLASH_LITE: [[ANSWER]]})
    pipeline, _, _ = make(cache, llm)
    with pytest.raises(QuotaExhausted):
        run(pipeline, eval_mode=True)
    assert ("generate", FLASH_LITE) not in llm.calls


def test_not_covered_reply_abstains_and_is_never_shown_raw(cache):
    llm = FakeLLM({HYDROGEN: [["NOT_", "COVERED"]]})
    pipeline, _, _ = make(cache, llm)
    events = run(pipeline)
    answer = named(events, "answer")[0]
    assert (answer["abstained"], answer["reason"]) == (True, "model")
    assert answer["text"] == NOT_IN_KB_TEXT
    assert "NOT_COVERED" not in text_of(events)
    assert ("verify", FLASH_LITE) not in llm.calls


def test_answer_that_only_starts_like_not_covered_is_shown_in_full(cache):
    llm = FakeLLM({HYDROGEN: [["NO", "T every plan includes this [S2]."]]})
    pipeline, _, _ = make(cache, llm)
    assert text_of(run(pipeline)) == "NOT every plan includes this [S2]."


def test_answer_nobody_could_check_is_shown_but_not_remembered(cache):
    llm = FakeLLM()
    llm.verdicts = RateLimited("busy")  # and the fake decide() answers None
    pipeline, _, _ = make(cache, llm)
    events = run(pipeline)
    statuses = [v["status"] for v in named(events, "verify")[0]["verdicts"]]
    assert statuses == ["unverified", "unverified"]
    assert events[-1][0] == "done"
    assert cache.stats()["answer"]["rows"] == 0


def test_answer_written_by_the_fallback_model_is_found_again(cache):
    busy = [ModelUnavailable("busy")]
    llm = FakeLLM({HYDROGEN: [busy], FLASH_LITE: [[ANSWER]]})
    pipeline, _, _ = make(cache, llm)
    run(pipeline)
    trace = named(run(pipeline), "done")[0]["trace"]
    generate = next(t for t in trace if t["stage"] == "generate")
    assert generate["cache_hit"] and generate["model"] == FLASH_LITE


def test_totals_count_every_call_of_the_fallback_checker(cache):
    llm = FakeLLM()
    llm.verdicts = RateLimited("busy")
    pipeline, _, _ = make(cache, llm)
    totals = named(run(pipeline), "done")[0]["totals"]
    assert totals["llm_calls"] == 3  # one answer, then one check per cited sentence


def test_missing_key_reaches_the_reader_as_a_clear_message(cache):
    error = MissingKey("no GEMINI_API_KEY")
    llm = FakeLLM(streams={HYDROGEN: [[error]], FLASH_LITE: [[error]]})
    pipeline, _, _ = make(cache, llm)
    name, data = run(pipeline)[-1]
    assert (name, data["message"]) == ("error", "no GEMINI_API_KEY")
