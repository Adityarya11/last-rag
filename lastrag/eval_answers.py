"""Runs the whole pipeline over a WixQA set and scores the answers."""

from __future__ import annotations

import argparse
import json
import random
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from tqdm import tqdm

from . import embed
from .answer import MARKER, PROMPT_VERSION
from .cache import Cache
from .data import QA, load_qa
from .evaluate import EVAL_SETS, git_sha
from .gate import load_threshold
from .llm import (
    LLM,
    PRICES,
    PRICES_CHECKED,
    ModelUnavailable,
    QuotaExhausted,
    RateLimited,
)
from .metrics import bootstrap_ci
from .pipeline import ChatConfig, Pipeline
from .retrieve import Retriever, RetrieverConfig

RUNS = Path(__file__).resolve().parent.parent / "runs" / "answers"
EVAL_ATTEMPTS = 6  # waits up to a minute between tries before giving up
EVAL_TIMEOUT_SECONDS = 300.0  # the free tier queues; 128 s was seen for one call
WORKERS = 4  # questions in flight; nearly all their time is spent waiting for Gemini
MAX_QUESTIONS = 60  # the free tier allows 20 answers a day, so all 200 take 10 days
ALREADY_ASKED = 7  # asked in the v1 run; kept so the two versions can be compared
SAMPLE_SEED = 0
ARTICLES = {"a", "an", "the"}


def token_f1(pred: str, gold: str) -> float:
    """Word overlap with the expert answer, as in SQuAD: 1.0 is the same words."""
    pred_tokens = _tokens(pred)
    gold_tokens = _tokens(gold)
    shared = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if shared == 0:
        return 0.0
    precision = shared / len(pred_tokens)
    recall = shared / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def _tokens(text: str) -> list[str]:
    words = re.findall(r"\w+", MARKER.sub("", text).lower())
    return [word for word in words if word not in ARTICLES]


def score_question(qa: QA, events: dict[str, dict]) -> dict:
    """One saved row: the answer, its counts, and the trace."""
    answer = events["answer"]
    done = events["done"]
    units = answer["units"]
    statuses = Counter(v["status"] for v in _verdicts(events))
    invalid = sum(len(unit["invalid"]) for unit in units)
    cited = {source_id for unit in units for source_id in unit["cites"]}
    article_of = {}
    for source in events.get("sources", {"sources": []})["sources"]:
        article_of[source["id"]] = source["article_id"]
    cited_articles = sorted({article_of[source_id] for source_id in cited})
    answered = not answer["abstained"]
    return {
        "question": qa.question,
        "gold": list(qa.gold),
        "answer": answer["text"],
        "gate_refused": answer["reason"] == "gate",
        "not_covered": answer["reason"] == "model",
        "best_similarity": done["gate"]["best"],
        "source_articles": list(article_of.values()),
        "cited_articles": cited_articles,
        "markers": invalid + sum(len(unit["cites"]) for unit in units),
        "invalid": invalid,
        "claims": sum(not unit["connective"] for unit in units),
        "uncited": sum(unit["uncited"] for unit in units),
        "supported": statuses["supported"],
        "unsupported": statuses["unsupported"],
        "unverified": statuses["unverified"],
        "cited_gold": bool(set(cited_articles) & set(qa.gold)) if answered else None,
        "token_f1": token_f1(answer["text"], qa.answer) if answered else None,
        "trace": done["trace"],
        "totals": done["totals"],
    }


def _verdicts(events: dict[str, dict]) -> list[dict]:
    return events.get("verify", {"verdicts": []})["verdicts"]


def summarize_answers(rows: list[dict]) -> dict:
    past_gate = [r for r in rows if not r["gate_refused"]]
    answered = [r for r in past_gate if not r["not_covered"]]
    judged = [{**r, "judged": r["supported"] + r["unsupported"]} for r in answered]
    metrics = {
        "gate_refusal_rate": _mean_ci([r["gate_refused"] for r in rows]),
        "not_covered_rate": _mean_ci([r["not_covered"] for r in past_gate]),
        "invalid_citation_rate": _mean_ci(_shares(answered, "invalid", "markers")),
        "uncited_unit_rate": _mean_ci(_shares(answered, "uncited", "claims")),
        "cited_gold_rate": _mean_ci([r["cited_gold"] for r in answered]),
        "supported_unit_rate": _mean_ci(_shares(judged, "supported", "judged")),
        "token_f1": _mean_ci([r["token_f1"] for r in answered]),
    }
    # a question whose model calls came from the cache says nothing about time or cost
    cold = [r for r in rows if not has_cached_call(r)]
    return {
        "n": len(rows),
        "n_answered": len(answered),
        "n_unverified_units": sum(r["unverified"] for r in rows),
        "metrics": metrics,
        "latency_ms": _latency(cold),
        "paid_equiv_usd_per_query": _mean(
            [r["totals"]["paid_equiv_usd"] for r in cold]
        ),
    }


def _shares(rows: list[dict], part: str, whole: str) -> list[float]:
    """part / whole for each question that has any."""
    return [r[part] / r[whole] for r in rows if r[whole]]


def _mean_ci(values: list) -> dict | None:
    if not values:
        return None
    lo, hi = bootstrap_ci(values)
    return {"mean": float(np.mean(values)), "lo": lo, "hi": hi, "n": len(values)}


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def has_cached_call(row: dict) -> bool:
    return any(stage["model"] and stage["cache_hit"] for stage in row["trace"])


def _latency(rows: list[dict]) -> dict[str, dict]:
    times: dict[str, list[float]] = {"total": []}
    for row in rows:
        times["total"].append(row["totals"]["ms"])
        for stage in row["trace"]:
            times.setdefault(stage["stage"], []).append(stage["ms"])
    return {stage: percentiles(ms) for stage, ms in times.items() if ms}


def percentiles(ms: list[float]) -> dict:
    return {
        "p50": float(np.percentile(ms, 50)),
        "p95": float(np.percentile(ms, 95)),
        "n": len(ms),
    }


def eval_sample(questions: list[QA]) -> list[QA]:
    """The capped question list. WixQA is ordered by phrasing, so the rest is random."""
    first = questions[:ALREADY_ASKED]
    others = questions[ALREADY_ASKED:]
    size = min(MAX_QUESTIONS - ALREADY_ASKED, len(others))
    return first + random.Random(SAMPLE_SEED).sample(others, size)


def evaluate(
    pipeline: Pipeline, questions: list[QA], path: Path, header: dict, workers: int = 1
) -> tuple[dict, bool]:
    """Answers every question not yet in the run file. False if the quota ran out."""
    rows = {}
    if path.exists():
        for row in json.loads(path.read_text(encoding="utf-8"))["queries"]:
            rows[row["question"]] = row
    todo = [qa for qa in questions if qa.question not in rows]
    stop = threading.Event()
    failures = []

    def answer(qa: QA) -> dict | None:
        if stop.is_set():
            return None
        try:
            events = dict(pipeline.run(qa.question, [], ChatConfig(), eval_mode=True))
        except (QuotaExhausted, RateLimited, ModelUnavailable) as e:
            stop.set()  # questions already in flight still finish and are saved
            failures.append(e)
            return None
        return score_question(qa, events)

    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(answer, qa) for qa in todo]
        for future in tqdm(as_completed(futures), total=len(todo), desc=path.stem):
            row = future.result()
            if row is None:
                continue
            rows[row["question"]] = row
            _save(path, header, _in_order(rows, questions))
    if failures:
        print(f"\nstopped: {failures[0]}. Rerun the same command to resume.")
    return _save(path, header, _in_order(rows, questions)), not failures


def _in_order(rows: dict[str, dict], questions: list[QA]) -> list[dict]:
    """Rows in dataset order, with any from a longer earlier run at the end."""
    order = dict.fromkeys(qa.question for qa in questions)
    asked = [rows[question] for question in order if question in rows]
    return asked + [row for question, row in rows.items() if question not in order]


def _save(path: Path, header: dict, rows: list[dict]) -> dict:
    run = {
        **header,
        "updated": datetime.now(UTC).isoformat(timespec="seconds"),
        "summary": summarize_answers(rows),
        "queries": rows,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run, indent=1), encoding="utf-8")
    return run


class OneAtATime:
    """A retriever that takes turns, so parallel questions don't slow its timings."""

    def __init__(self, retriever: Retriever):
        self._retriever = retriever
        self._lock = threading.Lock()

    def sources(self, query: str, cache: Cache | None):
        with self._lock:
            return self._retriever.sources(query, cache)


def run_path(qa_set: str, config: ChatConfig) -> Path:
    name = config.retriever.name.replace("|", "__")
    return RUNS / qa_set / f"{name}__{config.answer_model}__{PROMPT_VERSION}.json"


def _print_estimate(run: dict, total: int) -> None:
    rows = run["queries"]
    tokens_in = np.mean([r["totals"]["input_tokens"] for r in rows])
    tokens_out = np.mean([r["totals"]["output_tokens"] for r in rows])
    usd = run["summary"]["paid_equiv_usd_per_query"] or 0.0
    print(
        f"estimate for {total} questions: {tokens_in * total:,.0f} input and "
        f"{tokens_out * total:,.0f} output tokens, paid equivalent ${usd * total:.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=EVAL_SETS, default="expertwritten")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    all_questions = list(load_qa(args.set))
    questions = eval_sample(all_questions)
    config = ChatConfig()
    retriever = OneAtATime(Retriever(RetrieverConfig()))
    retriever.sources("warm up", None)  # model load stays out of the timings
    cache = Cache()
    llm = LLM(cache=cache, attempts=EVAL_ATTEMPTS, timeout_seconds=EVAL_TIMEOUT_SECONDS)
    pipeline = Pipeline(lambda _: retriever, llm, cache, embed, load_threshold())
    header = {
        "config": {"method": config.method, "reranker": config.reranker},
        "config_name": config.retriever.name,
        "model": config.answer_model,
        "prompt_version": PROMPT_VERSION,
        "qa_set": args.set,
        "n_planned": len(questions),
        "n_in_set": len(all_questions),
        "git": git_sha(),
        "prices": PRICES,
        "prices_checked": PRICES_CHECKED,
    }
    path = run_path(args.set, config)
    run, _ = evaluate(pipeline, questions[: args.limit], path, header, workers=WORKERS)
    print(json.dumps(run["summary"], indent=1))
    _print_estimate(run, len(questions))


if __name__ == "__main__":
    main()
