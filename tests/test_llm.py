import json
import os
from types import SimpleNamespace

import httpx2
import pytest
from google.genai import errors

from lastrag.cache import Cache
from lastrag.llm import (
    FLASH_LITE,
    HYDROGEN,
    LLM,
    EmptyResponse,
    MissingKey,
    ModelUnavailable,
    QuotaExhausted,
    RateLimited,
    Throttle,
    api_keys,
    paid_equiv,
)


def reply(text, finish="STOP", prompt=100, output=20, thoughts=5, cached=0):
    """One response (or stream chunk) shaped like the SDK's."""
    usage = SimpleNamespace(
        prompt_token_count=prompt,
        candidates_token_count=output,
        thoughts_token_count=thoughts,
        cached_content_token_count=cached,
    )
    candidate = SimpleNamespace(finish_reason=SimpleNamespace(name=finish))
    return SimpleNamespace(text=text, usage_metadata=usage, candidates=[candidate])


def quota_error(quota_id, delay="7s"):
    details = [
        {
            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
            "violations": [{"quotaId": quota_id, "quotaValue": "20"}],
        },
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay},
    ]
    body = {"code": 429, "status": "RESOURCE_EXHAUSTED", "details": details}
    return errors.ClientError(429, {"error": body})


PER_MINUTE = "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"
PER_DAY = "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
OVERLOADED = errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE"}})


class FakeClient:
    """Plays back a script: each item is a response, a list of chunks or an error."""

    def __init__(self, *script):
        self.script = list(script)
        self.calls = []
        self.models = self
        self.decisions = SimpleNamespace(create=self._create_decision)

    def _next(self, kwargs):
        self.calls.append(kwargs)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def generate_content(self, **kwargs):
        return self._next(kwargs)

    def generate_content_stream(self, **kwargs):
        for item in self._next(kwargs):
            if isinstance(item, Exception):
                raise item
            yield item

    def _create_decision(self, **kwargs):
        return self._next(kwargs)


@pytest.fixture
def cache(tmp_path):
    return Cache(tmp_path / "test.sqlite")


def make_llm(cache, *script, attempts=3):
    client = FakeClient(*script)
    sleeps = []
    llm = LLM(client, cache, attempts=attempts, sleep=sleeps.append)
    return llm, client, sleeps


def test_result_counts_thinking_as_output(cache):
    llm, _, _ = make_llm(cache, reply("ok", prompt=100, output=20, thoughts=5))
    result = llm.complete(FLASH_LITE, "sys", "hi")
    assert result.text == "ok"
    assert (result.input_tokens, result.output_tokens) == (100, 25)
    assert not result.cache_hit


def test_second_identical_call_never_reaches_the_client(cache):
    llm, client, _ = make_llm(cache, reply("ok"))
    first = llm.complete(FLASH_LITE, "sys", "hi")
    second = llm.complete(FLASH_LITE, "sys", "hi")
    assert second.cache_hit and second.text == first.text
    assert len(client.calls) == 1


def test_generation_params_are_part_of_the_cache_key(cache):
    llm, client, _ = make_llm(cache, reply("a"), reply("b"), reply("c"))
    llm.complete(FLASH_LITE, "sys", "hi")
    llm.complete(FLASH_LITE, "sys", "hi", thinking="low")
    llm.complete(FLASH_LITE, "sys", "hi", json_schema={"type": "object"})
    assert len(client.calls) == 3


def test_use_cache_false_calls_again(cache):
    llm, _, _ = make_llm(cache, reply("a"), reply("b"))
    llm.complete(FLASH_LITE, "sys", "hi")
    assert llm.complete(FLASH_LITE, "sys", "hi", use_cache=False).text == "b"


def test_empty_answer_raises_and_is_not_cached(cache):
    llm, _, _ = make_llm(cache, reply(""), reply("ok"))
    with pytest.raises(EmptyResponse):
        llm.complete(FLASH_LITE, "sys", "hi")
    assert llm.complete(FLASH_LITE, "sys", "hi").text == "ok"


def test_answer_cut_off_by_a_limit_is_not_cached(cache):
    llm, _, _ = make_llm(cache, reply("half", finish="MAX_TOKENS"), reply("ok"))
    llm.complete(FLASH_LITE, "sys", "hi")
    assert llm.complete(FLASH_LITE, "sys", "hi").text == "ok"


def test_per_minute_429_waits_the_servers_delay_then_succeeds(cache):
    llm, _, sleeps = make_llm(cache, quota_error(PER_MINUTE, "7s"), reply("ok"))
    assert llm.complete(FLASH_LITE, "sys", "hi").text == "ok"
    assert sleeps == [7.0]


def test_per_minute_429_that_never_clears_raises_rate_limited(cache):
    script = [quota_error(PER_MINUTE) for _ in range(3)]
    llm, client, _ = make_llm(cache, *script)
    with pytest.raises(RateLimited):
        llm.complete(FLASH_LITE, "sys", "hi")
    assert len(client.calls) == 3


def test_per_day_429_raises_at_once(cache):
    llm, client, sleeps = make_llm(cache, quota_error(PER_DAY))
    with pytest.raises(QuotaExhausted, match="daily quota used up on all 1 keys"):
        llm.complete(FLASH_LITE, "sys", "hi")
    assert len(client.calls) == 1 and sleeps == []


def test_spent_key_is_skipped_and_the_next_key_answers_at_once(cache):
    spent = FakeClient(quota_error(PER_DAY))
    fresh = FakeClient(reply("ok"), reply("again"))
    sleeps = []
    llm = LLM(cache=cache, attempts=1, sleep=sleeps.append)
    llm._clients = [spent, fresh]
    assert llm.complete(FLASH_LITE, "sys", "one").text == "ok"
    assert llm.complete(FLASH_LITE, "sys", "two").text == "again"
    assert len(spent.calls) == 1 and len(fresh.calls) == 2 and sleeps == []


def test_all_keys_spent_raises_quota_exhausted(cache):
    clients = [FakeClient(quota_error(PER_DAY)), FakeClient(quota_error(PER_DAY))]
    llm = LLM(cache=cache, sleep=lambda _: None)
    llm._clients = clients
    with pytest.raises(QuotaExhausted, match="all 2 keys"):
        llm.complete(FLASH_LITE, "sys", "hi")


def test_calls_take_turns_over_the_keys(cache):
    first, second = FakeClient(reply("a")), FakeClient(reply("b"))
    llm = LLM(cache=cache)
    llm._clients = [first, second]
    llm.complete(FLASH_LITE, "sys", "one")
    llm.complete(FLASH_LITE, "sys", "two")
    assert len(first.calls) == 1 and len(second.calls) == 1


def test_numbered_keys_are_read_in_order(monkeypatch):
    for name in ("GEMINI_API_KEY", "GEMINI_API_KEY_1", "GEMINI_API_KEY_2"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY_10", "k10")
    monkeypatch.setenv("GEMINI_API_KEY_2", "k2")
    monkeypatch.setenv("GEMINI_API_KEY_1", "k1")
    monkeypatch.setenv("GEMINI_API_KEY_3", "  ")
    assert api_keys() == ["k1", "k2", "k10"]


def test_overload_and_timeouts_are_retried_with_growing_waits(cache):
    timeout = httpx2.ReadTimeout("slow")
    llm, _, sleeps = make_llm(cache, OVERLOADED, timeout, reply("ok"))
    assert llm.complete(FLASH_LITE, "sys", "hi").text == "ok"
    assert sleeps == [2.0, 4.0]


def test_every_failed_attempt_is_logged_because_it_may_use_quota(cache, caplog):
    timeout = httpx2.ReadTimeout("slow")
    llm, _, _ = make_llm(cache, OVERLOADED, timeout, reply("ok"))
    llm.complete(FLASH_LITE, "sys", "a private question")
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 2
    assert f"{FLASH_LITE}: attempt 1 of 3 failed" in messages[0]
    assert "503" in messages[0]
    assert "ReadTimeout" in messages[1]
    assert "private" not in " ".join(messages)


def test_overload_that_never_clears_raises_model_unavailable(cache):
    llm, _, _ = make_llm(cache, OVERLOADED, attempts=1)
    with pytest.raises(ModelUnavailable):
        llm.complete(FLASH_LITE, "sys", "hi")


def test_bad_request_is_not_retried(cache):
    bad = errors.ClientError(400, {"error": {"code": 400, "status": "INVALID"}})
    llm, client, _ = make_llm(cache, bad)
    with pytest.raises(errors.ClientError):
        llm.complete(FLASH_LITE, "sys", "hi")
    assert len(client.calls) == 1


def test_stream_yields_tokens_then_exposes_the_result(cache):
    chunks = [reply("Go ", finish="STOP"), reply("home", prompt=100, output=9)]
    llm, _, _ = make_llm(cache, chunks)
    stream = llm.stream(HYDROGEN, "sys", "hi")
    assert list(stream) == ["Go ", "home"]
    assert stream.last.text == "Go home"
    assert stream.last.output_tokens == 14


def test_stream_is_cached_only_after_it_completes(cache):
    llm, client, _ = make_llm(cache, [reply("Go "), OVERLOADED], [reply("Go home")])
    broken = llm.stream(HYDROGEN, "sys", "hi")
    with pytest.raises(ModelUnavailable):
        list(broken)
    assert broken.last is None
    assert cache.stats()["llm"]["rows"] == 0

    assert list(llm.stream(HYDROGEN, "sys", "hi")) == ["Go home"]
    replay = llm.stream(HYDROGEN, "sys", "hi")
    assert list(replay) == ["Go home"] and replay.last.cache_hit
    assert len(client.calls) == 2


def test_stream_error_after_tokens_is_not_retried(cache):
    llm, client, _ = make_llm(cache, [reply("Go "), OVERLOADED], [reply("other")])
    seen = []
    with pytest.raises(ModelUnavailable):
        seen.extend(llm.stream(HYDROGEN, "sys", "hi"))
    assert seen == ["Go "] and len(client.calls) == 1


def test_stream_error_before_any_token_is_retried(cache):
    llm, _, _ = make_llm(cache, [OVERLOADED], [reply("ok")])
    assert list(llm.stream(HYDROGEN, "sys", "hi")) == ["ok"]


def test_paid_equivalent_uses_the_price_table():
    # hydrogen: $1.50 in, $7.50 out per million tokens
    assert paid_equiv(HYDROGEN, 1_000_000, 200_000) == pytest.approx(1.5 + 1.5)


def test_throttle_lets_a_burst_through_then_waits_for_the_window(monkeypatch):
    monkeypatch.setenv("LASTRAG_RPM_GEMINI_3_5_FLASH_LITE", "2")
    throttle = Throttle()
    assert throttle.reserve(FLASH_LITE, now=0.0) == 0
    assert throttle.reserve(FLASH_LITE, now=10.0) == 0
    assert throttle.reserve(FLASH_LITE, now=20.0) == pytest.approx(40.0)
    assert throttle.reserve(HYDROGEN, now=20.0) == 0


def decision(noul):
    return SimpleNamespace(answers={"q": SimpleNamespace(noul=noul)})


def test_decide_turns_the_probability_into_a_bool(cache):
    llm, _, _ = make_llm(cache, decision(0.97), decision(0.2))
    assert llm.decide("Supported?", "text one") is True
    assert llm.decide("Supported?", "text two") is False


def test_decide_returns_none_when_the_call_fails(cache):
    llm, _, _ = make_llm(cache, OVERLOADED, attempts=1)
    assert llm.decide("Supported?", "text") is None


def test_json_schema_reaches_the_request(cache):
    schema = {"type": "array", "items": {"type": "integer"}}
    llm, client, _ = make_llm(cache, reply("[1]"))
    result = llm.complete(FLASH_LITE, "sys", "hi", json_schema=schema)
    assert json.loads(result.text) == [1]
    config = client.calls[0]["config"]
    assert config.response_json_schema == schema
    assert config.response_mime_type == "application/json"


def test_missing_key_is_named_in_the_error(cache, monkeypatch):
    for name in list(os.environ):
        if name.startswith("GEMINI_API_KEY"):
            monkeypatch.delenv(name)
    monkeypatch.setattr("lastrag.llm.load_dotenv", lambda: None)
    with pytest.raises(MissingKey, match="GEMINI_API_KEY"):
        LLM(cache=cache).complete(FLASH_LITE, "sys", "hi")
