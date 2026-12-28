"""Gemini calls with a disk cache, a rate limit and retries."""

# What the docs and a live probe said on 2026-12-27 (google-genai 3.12):
# - aistudio.google.com/docs shows the newer Interactions API; generate_content and
#   generate_content_stream still work and are what is used here.
# - Thinking: ThinkingConfig(thinking_level=...). Hydrogen takes low|medium|high|xhigh,
#   flash-lite also takes minimal. Thinking tokens are billed as output.
# - JSON mode: response_mime_type="application/json" plus response_json_schema.
# - usage_metadata: prompt_token_count, candidates_token_count, thoughts_token_count and
#   cached_content_token_count, any of them may be None. In a stream the last chunk has
#   the final counts.
# - A 429 body carries google.rpc.QuotaFailure (quotaId contains PerMinute or PerDay)
#   and google.rpc.RetryInfo (retryDelay such as "37s"). Daily quotas reset at midnight
#   Pacific time.
# - An overloaded model answers 503 UNAVAILABLE, or accepts the request and hangs.
# - Decisions API: client.decisions.create needs api_version v1beta. A yes/no question
#   has type "noul" and its answer is the probability of yes.

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, replace

import httpx2  # the HTTP library google-genai uses; its errors come through unwrapped
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from .cache import Cache, make_key
from .schema import StageTrace

HYDROGEN = "gemini-4-hydrogen"
FLASH_LITE = "gemini-3.5-flash-lite"
DECISION = "gemini-decision-1"

# USD per million tokens (input, output), paid standard tier. The free tier costs $0.
PRICES = {HYDROGEN: (1.50, 7.50), FLASH_LITE: (0.30, 2.50), DECISION: (0.10, 0.0)}
PRICES_CHECKED = "2026-12-27"

DEFAULT_RPM = 10
WINDOW_SECONDS = 60.0
FIRST_BACKOFF_SECONDS = 2.0
MAX_BACKOFF_SECONDS = 60.0
YES_THRESHOLD = 0.5

log = logging.getLogger("lastrag")


class QuotaExhausted(Exception):
    """The daily free quota is used up; waiting a minute will not help."""


class RateLimited(Exception):
    """Too many requests per minute, and retrying did not help."""


class ModelUnavailable(Exception):
    """The model is overloaded, timed out or dropped the connection."""


class EmptyResponse(Exception):
    """The model answered with no text."""


class MissingKey(Exception):
    """There is no API key, so no model can be called."""


# everything a model call can raise that is about the service and not about our code
LLM_ERRORS = (
    QuotaExhausted,
    RateLimited,
    ModelUnavailable,
    EmptyResponse,
    MissingKey,
    errors.APIError,
)


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int  # thinking included, because it is billed as output
    cached_tokens: int
    ms: float
    cache_hit: bool
    paid_equiv_usd: float


def paid_equiv(model: str, input_tokens: int, output_tokens: int) -> float:
    """What the call would cost on the paid tier."""
    input_price, output_price = PRICES[model]
    return (input_tokens * input_price + output_tokens * output_price) / 1e6


def to_trace(stage: str, result: LLMResult) -> StageTrace:
    """The trace row of a model call. A cached one used no tokens and cost nothing."""
    if result.cache_hit:
        return StageTrace(stage, result.ms, True, model=result.model)
    return StageTrace(
        stage,
        result.ms,
        False,
        model=result.model,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        cached_tokens=result.cached_tokens,
        paid_equiv_usd=result.paid_equiv_usd,
    )


class Throttle:
    """At most N calls per model in any 60 seconds."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._slots: dict[str, deque[float]] = defaultdict(deque)

    def reserve(self, model: str, now: float, key_index: int = 0) -> float:
        """Books the next free slot and returns how many seconds to wait for it."""
        limit = _rpm(model)
        with self._lock:
            # every key has its own per-minute allowance
            slots = self._slots[f"{key_index}/{model}"]
            start = now
            if len(slots) == limit:
                start = max(now, slots.popleft() + WINDOW_SECONDS)
            slots.append(start)
        return start - now


def api_keys() -> list[str]:
    """GEMINI_API_KEY and GEMINI_API_KEY_1, _2, ... in order, skipping empty ones."""
    keys = []
    for name in sorted(os.environ, key=_key_order):
        if re.fullmatch(r"GEMINI_API_KEY(_\d+)?", name) and os.environ[name].strip():
            keys.append(os.environ[name].strip())
    return keys


def _key_order(name: str) -> int:
    number = name.removeprefix("GEMINI_API_KEY_")
    return int(number) if number.isdigit() else 0


def _rpm(model: str) -> int:
    name = re.sub(r"[^A-Z0-9]", "_", model.upper())
    return int(os.environ.get(f"LASTRAG_RPM_{name}", DEFAULT_RPM))


class LLM:
    def __init__(
        self,
        client=None,
        cache: Cache | None = None,
        attempts: int = 5,
        timeout_seconds: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._clients = [client] if client is not None else None
        self._dead: dict[str, set[int]] = defaultdict(set)  # model to spent keys
        self._turn = 0
        self._pick_lock = threading.Lock()
        self._create_lock = threading.Lock()
        self.cache = cache
        self.attempts = attempts
        self.timeout_seconds = timeout_seconds
        self._sleep = sleep
        self._throttle = Throttle()

    @property
    def clients(self) -> list:
        # created on the first call, so the app can start without a key
        with self._create_lock:
            return self._create_clients()

    def _create_clients(self) -> list:
        if self._clients is None:
            load_dotenv()
            keys = api_keys()
            if not keys:
                raise MissingKey(
                    "There is no GEMINI_API_KEY in .env, so new questions can't be "
                    "answered. Questions answered before still work."
                )
            options = types.HttpOptions(
                api_version="v1beta",
                timeout=int(self.timeout_seconds * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),  # retried here
            )
            clients = []
            for key in keys:
                clients.append(genai.Client(api_key=key, http_options=options))
            self._clients = clients  # set whole, so a second thread never sees half
        return self._clients

    def _pick(self, model: str) -> int:
        """The next key that still has quota for this model, taking turns."""
        clients = self.clients
        with self._pick_lock:
            usable = []
            for index in range(len(clients)):
                if index not in self._dead[model]:
                    usable.append(index)
            if not usable:
                raise QuotaExhausted(
                    f"{model}: daily quota used up on all {len(clients)} keys"
                )
            self._turn += 1
            return usable[self._turn % len(usable)]

    def _retire(self, model: str, index: int) -> None:
        with self._pick_lock:
            self._dead[model].add(index)

    def complete(
        self,
        model: str,
        system: str,
        prompt: str,
        *,
        json_schema: dict | None = None,
        thinking: str | None = None,
        use_cache: bool = True,
    ) -> LLMResult:
        key = _key(model, system, prompt, json_schema, thinking)
        hit = self._cached(key, use_cache)
        if hit:
            return hit

        config = _config(system, json_schema, thinking)

        def call(client) -> tuple[object, float]:
            start = time.perf_counter()
            response = client.models.generate_content(
                model=model, contents=prompt, config=config
            )
            return response, _ms_since(start)

        response, ms = self._with_retries(model, call)
        result = _result(model, response.text or "", response.usage_metadata, ms)
        if not result.text.strip():
            raise EmptyResponse(f"{model}: empty reply")
        if _finished(response):
            self._store(key, result)
        return result

    def stream(
        self,
        model: str,
        system: str,
        prompt: str,
        *,
        thinking: str | None = None,
        use_cache: bool = True,
    ) -> TokenStream:
        key = _key(model, system, prompt, None, thinking)
        config = _config(system, None, thinking)
        return TokenStream(self, model, prompt, config, key, use_cache)

    def decide(self, question: str, context: str) -> bool | None:
        """Yes or no from the Decisions API, or None if it could not answer."""
        questions = {"q": {"type": "noul", "instructions": question}}
        index = self._pick(DECISION)
        self._wait_for_slot(DECISION, index)
        try:
            response = self.clients[index].decisions.create(
                model=DECISION, input=context, questions=questions
            )
            return response.answers["q"].noul >= YES_THRESHOLD
        except Exception:  # noqa: BLE001
            # last resort of the verifier; the SDK raises private error classes here
            return None

    def _cached(self, key: str, use_cache: bool) -> LLMResult | None:
        if self.cache is None or not use_cache:
            return None
        start = time.perf_counter()
        value = self.cache.get("llm", key)
        if value is None:
            return None
        return replace(LLMResult(**value), cache_hit=True, ms=_ms_since(start))

    def _store(self, key: str, result: LLMResult) -> None:
        if self.cache is not None:
            self.cache.put("llm", key, asdict(result))

    def _wait_for_slot(self, model: str, key_index: int) -> None:
        wait = self._throttle.reserve(model, time.monotonic(), key_index)
        if wait > 0:
            self._sleep(wait)

    def _with_retries(self, model: str, call: Callable):
        """Runs call(client), waiting and trying again when the failure may pass."""
        attempt = 1
        while True:
            index = self._pick(model)
            self._wait_for_slot(model, index)
            start = time.perf_counter()
            try:
                return call(self.clients[index])
            except (errors.APIError, httpx2.TransportError) as e:
                # a failed attempt may still count against the daily quota
                reason = getattr(e, "code", None) or type(e).__name__
                seconds = _ms_since(start) / 1000
                log.warning(
                    f"{model}: attempt {attempt} of {self.attempts} failed "
                    f"after {seconds:.0f} s ({reason}, key {index + 1})"
                )
                failure = _failure(model, e)
                if failure is e:
                    raise
                if isinstance(failure, QuotaExhausted):
                    # this key is spent; the next try uses another one, free of charge
                    self._retire(model, index)
                    continue
                if attempt == self.attempts:
                    raise failure from e
                self._sleep(_retry_delay(e, attempt))
                attempt += 1


class TokenStream:
    """Iterate for the text pieces; .last holds the LLMResult once it has finished."""

    def __init__(self, llm: LLM, model, prompt, config, key: str, use_cache: bool):
        self._llm = llm
        self._model = model
        self._prompt = prompt
        self._config = config
        self._key = key
        self._use_cache = use_cache
        self.last: LLMResult | None = None

    def __iter__(self) -> Iterator[str]:
        hit = self._llm._cached(self._key, self._use_cache)
        if hit:
            yield hit.text
            self.last = hit
            return

        # only opening the stream is retried: once text is on screen, starting again
        # would show the reader a second, different answer
        start, chunk, chunks = self._llm._with_retries(self._model, self._open)
        pieces = []
        try:
            while chunk is not None:
                if chunk.text:
                    pieces.append(chunk.text)
                    yield chunk.text
                final = chunk
                chunk = next(chunks, None)
        except (errors.APIError, httpx2.TransportError) as e:
            raise _failure(self._model, e) from e

        text = "".join(pieces)
        if not text.strip():
            raise EmptyResponse(f"{self._model}: empty reply")
        result = _result(self._model, text, final.usage_metadata, _ms_since(start))
        if _finished(final):
            self._llm._store(self._key, result)
        self.last = result

    def _open(self, client) -> tuple[float, object, Iterator]:
        """Starts the request and waits for the first chunk."""
        start = time.perf_counter()
        chunks = iter(
            client.models.generate_content_stream(
                model=self._model, contents=self._prompt, config=self._config
            )
        )
        first = next(chunks, None)
        if first is None:
            raise EmptyResponse(f"{self._model}: empty reply")
        return start, first, chunks


def _key(model, system, prompt, json_schema, thinking) -> str:
    params = json.dumps({"schema": json_schema, "thinking": thinking}, sort_keys=True)
    return make_key(model, system, prompt, params)


def _config(system, json_schema, thinking) -> types.GenerateContentConfig:
    config = types.GenerateContentConfig(system_instruction=system)
    if json_schema is not None:
        config.response_mime_type = "application/json"
        config.response_json_schema = json_schema
    if thinking is not None:
        config.thinking_config = types.ThinkingConfig(thinking_level=thinking)
    return config


def _result(model: str, text: str, usage, ms: float) -> LLMResult:
    input_tokens = usage.prompt_token_count or 0
    output_tokens = (usage.candidates_token_count or 0) + (
        usage.thoughts_token_count or 0
    )
    return LLMResult(
        text=text,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_tokens=usage.cached_content_token_count or 0,
        ms=ms,
        cache_hit=False,
        paid_equiv_usd=paid_equiv(model, input_tokens, output_tokens),
    )


def _finished(response) -> bool:
    """True when the model stopped on its own, not at a length or safety limit."""
    if not response.candidates:
        return False
    reason = response.candidates[0].finish_reason
    return reason is not None and reason.name == "STOP"


def _ms_since(start: float) -> float:
    return (time.perf_counter() - start) * 1000


def _failure(model: str, e: Exception) -> Exception:
    """The error to show callers: one of ours if waiting could help, else e itself."""
    if isinstance(e, httpx2.TransportError) or e.code >= 500:
        return ModelUnavailable(f"{model}: overloaded or not responding")
    if e.code != 429:
        return e
    for detail in _error_details(e):
        for violation in detail.get("violations", []):
            quota = violation.get("quotaId", "")
            if "PerDay" in quota:
                limit = violation.get("quotaValue", "unknown")
                return QuotaExhausted(
                    f"{model}: daily quota used up ({quota}, limit {limit})"
                )
    return RateLimited(f"{model}: too many requests per minute")


def _retry_delay(e: Exception, attempt: int) -> float:
    """The server's own delay if it sent one, else 2, 4, 8... seconds up to 60."""
    if isinstance(e, errors.APIError):
        for detail in _error_details(e):
            if "retryDelay" in detail:
                return float(detail["retryDelay"].rstrip("s"))
    return min(FIRST_BACKOFF_SECONDS * 2 ** (attempt - 1), MAX_BACKOFF_SECONDS)


def _error_details(e: errors.APIError) -> list[dict]:
    if not isinstance(e.details, dict):
        return []
    return e.details.get("error", {}).get("details", [])
