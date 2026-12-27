"""The abstain gate: if nothing in the index is close to the question, don't answer."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .data import load_qa
from .embed import embed_queries
from .evaluate import EVAL_SETS, git_sha
from .retrieve import Retriever, RetrieverConfig

ROOT = Path(__file__).resolve().parent.parent
THRESHOLD_PATH = ROOT / "runs" / "gate" / "threshold.json"
OFFTOPIC_PATH = ROOT / "evalsets" / "offtopic.json"
PERCENTILES = (1, 2, 5, 10, 50)
THRESHOLD_PERCENTILE = "p2"  # refuses about 2% of its own set by construction
# Synthetic questions were written from the articles and sit much closer to them than
# real ones: their p2 refuses over half of the real questions. It is saved to show that.
CALIBRATION_SET = "simulated"
REJECTED_SET = "synthetic"
BATCH = 256

NOT_IN_KB_TEXT = (
    "I couldn't find this in the Wix help center articles I have, so I won't guess."
)


def should_abstain(best: float, threshold: float) -> bool:
    return best < threshold


def load_threshold(path: Path = THRESHOLD_PATH) -> float:
    return json.loads(path.read_text(encoding="utf-8"))["threshold"]


def percentiles(scores: np.ndarray) -> dict[str, float]:
    return {f"p{p}": float(np.percentile(scores, p)) for p in PERCENTILES}


def best_similarities(queries: np.ndarray, documents: np.ndarray) -> np.ndarray:
    """For each query vector, the cosine similarity of its closest document."""
    best = []
    for start in range(0, len(queries), BATCH):
        scores = queries[start : start + BATCH] @ documents.T
        best.append(scores.max(axis=1))
    return np.concatenate(best)


def _score(questions: list[str]) -> np.ndarray:
    table = Retriever(RetrieverConfig()).table
    column = table.to_arrow()["vector"].combine_chunks()
    documents = column.flatten().to_numpy().reshape(len(column), -1)
    return best_similarities(embed_queries(questions), documents)


def calibration(scores: dict[str, np.ndarray]) -> dict:
    """The threshold, with the percentiles of every set it could have come from."""
    tables = {name: percentiles(values) for name, values in scores.items()}
    return {
        "calibrated_on": CALIBRATION_SET,
        "n": len(scores[CALIBRATION_SET]),
        "percentiles": tables,
        "threshold": tables[CALIBRATION_SET][THRESHOLD_PERCENTILE],
    }


def calibrate() -> None:
    """Sets the threshold from questions that are all in scope."""
    scores = {}
    for name in (CALIBRATION_SET, REJECTED_SET):
        scores[name] = _score([qa.question for qa in load_qa(name)])
    run = {
        "config_name": RetrieverConfig().name,
        **calibration(scores),
        "git": git_sha(),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    THRESHOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    THRESHOLD_PATH.write_text(json.dumps(run, indent=1), encoding="utf-8")


def check() -> None:
    """Measures the gate on the 400 test questions and the 30 off-topic ones."""
    run = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    threshold = run["threshold"]
    rejected = run["percentiles"][REJECTED_SET][THRESHOLD_PERCENTILE]
    run["false_refusals"] = {}
    for qa_set in EVAL_SETS:
        scores = _score([qa.question for qa in load_qa(qa_set)])
        refused = int((scores < threshold).sum())
        run["false_refusals"][qa_set] = {
            "n": len(scores),
            "refused": refused,
            "rate": refused / len(scores),
            "held_out": qa_set != CALIBRATION_SET,
            "refused_at_synthetic_threshold": int((scores < rejected).sum()),
        }

    items = json.loads(OFFTOPIC_PATH.read_text(encoding="utf-8"))
    rows = []
    for item, score in zip(items, _score([item["question"] for item in items])):
        caught = bool(should_abstain(score, threshold))
        rows.append({**item, "best": float(score), "caught": caught})
    run["offtopic"] = {
        "n": len(rows),
        "caught": sum(row["caught"] for row in rows),
        "questions": rows,
    }
    THRESHOLD_PATH.write_text(json.dumps(run, indent=1), encoding="utf-8")
    print(json.dumps(run, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["calibrate", "check"])
    args = parser.parse_args()
    if args.command == "calibrate":
        calibrate()
    else:
        check()


if __name__ == "__main__":
    main()
