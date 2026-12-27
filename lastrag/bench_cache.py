"""Times the same questions with empty caches and with full ones."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from . import embed
from .cache import Cache
from .data import load_qa
from .eval_answers import has_cached_call, percentiles, run_path
from .evaluate import EVAL_SETS, git_sha
from .gate import load_threshold
from .llm import LLM
from .pipeline import ChatConfig, Pipeline
from .retrieve import Retriever, RetrieverConfig

BENCH_PATH = Path(__file__).resolve().parent.parent / "runs" / "cache" / "bench.json"
NOTE = (
    "Cold end-to-end times come from the answer eval run, so their model time is "
    "network time from that day. Warm times leave out the replayed token stream."
)


class NoClient:
    """Stands in for Gemini, so a cache miss fails instead of calling the API."""

    @property
    def models(self):
        raise RuntimeError("the cache benchmark must not call the API")

    decisions = models


def bench_retrieval(retriever, questions: list[str], cache: Cache) -> dict:
    """Embedding and search times, first with empty caches and then with full ones."""
    cache.clear("query_embedding")
    cache.clear("retrieval")
    times = {"cold": {}, "warm": {}}
    for state in ("cold", "warm"):
        for question in questions:
            _, _, traces = retriever.sources(question, cache)
            for trace in traces:
                times[state].setdefault(trace.stage, []).append(trace.ms)
    stages = {}
    for stage in times["cold"]:
        stages[stage] = {
            "cold": percentiles(times["cold"][stage]),
            "warm": percentiles(times["warm"][stage]),
        }
    return {"n": len(questions), "stages": stages}


def bench_end_to_end(pipeline, eval_rows: list[dict]) -> dict | None:
    """Replays evaluated questions from cache, beside the time they first took."""
    cold = []
    warm = []
    for row in eval_rows:
        if has_cached_call(row):
            continue  # its saved time is not a cold one
        events = dict(pipeline.run(row["question"], [], ChatConfig()))
        done = events.get("done")
        if done is None or not all(s["cache_hit"] for s in done["trace"] if s["model"]):
            continue
        cold.append(row["totals"]["ms"])
        warm.append(done["totals"]["ms"])
    if not cold:
        return None
    return {"n": len(cold), "cold": percentiles(cold), "warm": percentiles(warm)}


def main() -> None:
    questions = []
    eval_rows = []
    for qa_set in EVAL_SETS:
        questions += [qa.question for qa in load_qa(qa_set)]
        path = run_path(qa_set, ChatConfig())
        if path.exists():
            eval_rows += json.loads(path.read_text(encoding="utf-8"))["queries"]

    cache = Cache()
    retriever = Retriever(RetrieverConfig())
    retriever.sources("warm up", None)  # model load stays out of the timings
    llm = LLM(NoClient(), cache, attempts=1)
    pipeline = Pipeline(lambda _: retriever, llm, cache, embed, load_threshold())
    run = {
        "retrieval": bench_retrieval(retriever, questions, cache),
        "end_to_end": bench_end_to_end(pipeline, eval_rows),
        "note": NOTE,
        "git": git_sha(),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    BENCH_PATH.parent.mkdir(parents=True, exist_ok=True)
    BENCH_PATH.write_text(json.dumps(run, indent=1), encoding="utf-8")
    print(json.dumps(run, indent=1))


if __name__ == "__main__":
    main()
