"""One chat turn, from message to verified answer, as a stream of events."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field

from google.genai import errors

from .answer import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    Unit,
    build_prompt,
    is_not_covered,
    parse_units,
    visible_tokens,
)
from .cache import Cache, make_key, normalise_question
from .gate import NOT_IN_KB_TEXT, should_abstain
from .llm import FLASH_LITE, HYDROGEN, LLM, LLM_ERRORS, to_trace
from .retrieve import Method, RetrieverConfig
from .schema import Source, StageTrace
from .verify import highlight, verify

HISTORY_MESSAGES = 6  # the last 3 turns
HISTORY_CHARS = 600  # enough of an old answer to resolve "that"
REPLAY_CHARS = 20  # piece size when a cached answer is streamed again
BUSY_SECONDS = 300.0  # how long to skip a model that just failed; congestion lasts

THINKING = {HYDROGEN: "low", FLASH_LITE: "minimal"}

REWRITE_SYSTEM = """You turn the last message of a chat about Wix into one question \
that makes sense on its own.
Replace words like "it" or "that" with what they refer to in the conversation.
Keep the user's meaning and add nothing.
Reply with the question only."""

Event = tuple[str, dict]


@dataclass(frozen=True)
class ChatConfig:
    method: Method = "dense"
    reranker: str = "off"
    answer_model: str = HYDROGEN
    use_cache: bool = True

    @property
    def retriever(self) -> RetrieverConfig:
        return RetrieverConfig(method=self.method, reranker=self.reranker)


@dataclass
class _Turn:
    """What one run() call carries from stage to stage."""

    config: ChatConfig
    cache: Cache | None
    eval_mode: bool
    stage: str = "retrieve"  # named in the error event
    traces: list[StageTrace] = field(default_factory=list)

    def record(self, trace: StageTrace) -> Event:
        self.traces.append(trace)
        return "stage", asdict(trace)


class Pipeline:
    def __init__(
        self,
        retriever_factory: Callable,
        llm: LLM,
        cache: Cache,
        embedder,
        threshold: float,
    ):
        self.retriever_factory = retriever_factory
        self.llm = llm
        self.cache = cache
        self.embedder = embedder
        self.threshold = threshold
        self._busy_until: dict[str, float] = {}

    def run(
        self,
        message: str,
        history: list[dict],
        config: ChatConfig,
        eval_mode: bool = False,
    ) -> Iterator[Event]:
        """Yields the events of one turn. In eval mode model errors are raised."""
        turn = _Turn(config, self.cache if config.use_cache else None, eval_mode)
        try:
            yield from self._run(turn, message, history)
        except LLM_ERRORS as e:
            if eval_mode:
                raise
            yield "error", {"stage": turn.stage, "message": _error_message(e)}

    def _run(self, turn: _Turn, message: str, history: list[dict]) -> Iterator[Event]:
        query = message
        if history:
            query, trace = rewrite(message, history, self.llm, turn.config.use_cache)
            yield "rewrite", {"query": query}
            yield turn.record(trace)

        retriever = self.retriever_factory(turn.config.retriever)
        sources, best, traces = retriever.sources(query, turn.cache)
        for trace in traces:
            yield turn.record(trace)

        # the gate only compares two numbers, so it is "cached" when its score is
        yield turn.record(StageTrace("gate", 0.0, traces[-1].cache_hit))
        if should_abstain(best, self.threshold):
            yield "answer", _abstained("gate")
        else:
            stored = self._stored(turn, query)
            if stored:
                yield from self._replay(turn, *stored)
            else:
                yield from self._answer(turn, query, sources)
        gate = {"best": best, "threshold": self.threshold}
        yield (
            "done",
            {
                "trace": [asdict(trace) for trace in turn.traces],
                "totals": _totals(turn.traces),
                "gate": gate,
            },
        )

    def _answer(
        self, turn: _Turn, query: str, sources: list[Source]
    ) -> Iterator[Event]:
        yield "sources", {"sources": [asdict(s) for s in sources]}

        turn.stage = "generate"
        result = yield from self._generate(turn, build_prompt(query, sources))
        entry = {
            "text": result.text,
            "sources": [asdict(s) for s in sources],
            "answer": _abstained("model"),
            "verdicts": None,
        }
        if is_not_covered(result.text):
            yield "answer", entry["answer"]
            self._store(turn, query, result.model, entry)
            return

        turn.stage = "parse"
        start = time.perf_counter()
        units = parse_units(result.text, {s.id for s in sources})
        yield turn.record(StageTrace("parse", _ms_since(start), False))
        entry["answer"] = _answered(result.text, units)
        yield "answer", entry["answer"]

        turn.stage = "verify"
        verdicts = yield from self._check(turn, units, sources)
        entry["verdicts"] = [asdict(v) for v in verdicts]
        yield "verify", {"verdicts": entry["verdicts"]}

        # an unverified unit means the judge failed; asking again may fix it
        if all(v.status != "unverified" for v in verdicts):
            self._store(turn, query, result.model, entry)

    def _generate(self, turn: _Turn, prompt: str) -> Iterator[Event]:
        """Streams tokens and returns the LLMResult, on another model if one is busy."""
        failed_ms = 0.0
        models = self._models(turn)
        for model in models:
            start = time.perf_counter()
            stream = self.llm.stream(
                model,
                SYSTEM_PROMPT,
                prompt,
                thinking=THINKING[model],
                use_cache=turn.config.use_cache,
            )
            shown = False
            try:
                for text in visible_tokens(stream):
                    shown = True
                    yield "token", {"text": text}
            except LLM_ERRORS:
                self._busy_until[model] = time.monotonic() + BUSY_SECONDS
                failed_ms += _ms_since(start)
                # never swap models under text the reader has already seen
                if shown or model == models[-1]:
                    raise
                continue
            trace = to_trace("generate", stream.last)
            trace.ms += failed_ms  # the reader waited for the failed attempt too
            yield turn.record(trace)
            return stream.last
        raise AssertionError("unreachable: the last model returns or raises")

    def _models(self, turn: _Turn) -> list[str]:
        """The models to try, in order. An eval run only ever uses the one it names."""
        wanted = turn.config.answer_model
        if turn.eval_mode or wanted == FLASH_LITE:
            return [wanted]
        if time.monotonic() < self._busy_until.get(wanted, 0.0):
            return [FLASH_LITE]
        return [wanted, FLASH_LITE]

    def _check(
        self, turn: _Turn, units: list[Unit], sources: list[Source]
    ) -> Iterator[Event]:
        """Verifies and highlights the cited units; returns their verdicts."""
        verdicts, trace = verify(
            units,
            sources,
            self.llm,
            allow_fallback=not turn.eval_mode,
            use_cache=turn.config.use_cache,
        )
        if trace is None:
            return verdicts
        yield turn.record(trace)

        turn.stage = "highlight"
        start = time.perf_counter()
        text_of = {s.id: s.text for s in sources}
        pairs = [(units[v.i].text, text_of[v.source]) for v in verdicts]
        spans, hits = highlight(pairs, self.embedder, turn.cache)
        for verdict, span in zip(verdicts, spans):
            verdict.span = span
        all_cached = hits == len(pairs)
        yield turn.record(StageTrace("highlight", _ms_since(start), all_cached))
        return verdicts

    def _answer_key(self, turn: _Turn, query: str, model: str) -> str:
        name = turn.config.retriever.name
        return make_key(normalise_question(query), name, model, PROMPT_VERSION)

    def _store(self, turn: _Turn, query: str, model: str, entry: dict) -> None:
        if turn.cache:
            turn.cache.put("answer", self._answer_key(turn, query, model), entry)

    def _stored(self, turn: _Turn, query: str) -> tuple[dict, str, float] | None:
        """A finished answer to this question, the model that wrote it, lookup time."""
        if turn.cache is None:
            return None
        start = time.perf_counter()
        models = [turn.config.answer_model]
        if not turn.eval_mode and FLASH_LITE not in models:
            models.append(FLASH_LITE)  # written there while the first model was busy
        for model in models:
            entry = turn.cache.get("answer", self._answer_key(turn, query, model))
            if entry:
                return entry, model, _ms_since(start)
        return None

    def _replay(
        self, turn: _Turn, entry: dict, model: str, lookup_ms: float
    ) -> Iterator[Event]:
        """The same events as the first time, all marked as cache hits."""
        yield "sources", {"sources": entry["sources"]}
        answer = entry["answer"]
        if not answer["abstained"]:
            text = entry["text"]
            for start in range(0, len(text), REPLAY_CHARS):
                yield "token", {"text": text[start : start + REPLAY_CHARS]}
        yield turn.record(StageTrace("generate", lookup_ms, True, model=model))
        if answer["abstained"]:
            yield "answer", answer
            return

        yield turn.record(StageTrace("parse", 0.0, True))
        yield "answer", answer
        if entry["verdicts"]:
            yield turn.record(StageTrace("verify", 0.0, True, model=FLASH_LITE))
            yield turn.record(StageTrace("highlight", 0.0, True))
        yield "verify", {"verdicts": entry["verdicts"]}


def rewrite(
    message: str, history: list[dict], llm: LLM, use_cache: bool = True
) -> tuple[str, StageTrace]:
    """The follow-up as a standalone question."""
    lines = []
    for turn in history[-HISTORY_MESSAGES:]:
        lines.append(f"{turn['role']}: {turn['text'][:HISTORY_CHARS]}")
    prompt = "\n".join(lines) + f"\n\nLast message: {message}"

    start = time.perf_counter()
    try:
        result = llm.complete(
            FLASH_LITE,
            REWRITE_SYSTEM,
            prompt,
            thinking=THINKING[FLASH_LITE],
            use_cache=use_cache,
        )
    except LLM_ERRORS:
        previous = [turn["text"] for turn in history if turn["role"] == "user"]
        query = " ".join([*previous[-1:], message])
        return query, StageTrace("rewrite", _ms_since(start), False)
    return result.text.strip(), to_trace("rewrite", result)


def _answered(text: str, units: list[Unit]) -> dict:
    rows = [asdict(unit) for unit in units]
    return {"units": rows, "abstained": False, "reason": None, "text": text}


def _abstained(reason: str) -> dict:
    return {"units": [], "abstained": True, "reason": reason, "text": NOT_IN_KB_TEXT}


def _totals(traces: list[StageTrace]) -> dict:
    calls = [t for t in traces if t.model and not t.cache_hit]
    return {
        "ms": sum(t.ms for t in traces),
        "llm_calls": sum(t.calls for t in calls),
        "input_tokens": sum(t.input_tokens for t in traces),
        "output_tokens": sum(t.output_tokens for t in traces),
        "cost_usd": 0.0,  # free tier
        "paid_equiv_usd": sum(t.paid_equiv_usd for t in traces),
    }


def _error_message(e: Exception) -> str:
    if isinstance(e, errors.APIError):
        return f"Gemini refused the request ({e.code} {e.status})"
    return str(e)


def _ms_since(start: float) -> float:
    return (time.perf_counter() - start) * 1000
