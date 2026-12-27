import json

import numpy as np
import pytest

from lastrag.gate import (
    best_similarities,
    calibration,
    load_threshold,
    percentiles,
    should_abstain,
)


def test_only_scores_below_the_threshold_abstain():
    assert should_abstain(0.49, 0.5)
    assert not should_abstain(0.5, 0.5)
    assert not should_abstain(0.51, 0.5)


def test_threshold_is_the_second_percentile():
    table = percentiles(np.arange(101) / 100)
    assert table["p2"] == pytest.approx(0.02)
    assert table["p50"] == pytest.approx(0.50)
    assert set(table) == {"p1", "p2", "p5", "p10", "p50"}


def test_threshold_is_read_from_the_run_file(tmp_path):
    path = tmp_path / "threshold.json"
    path.write_text(json.dumps({"threshold": 0.61}), encoding="utf-8")
    assert load_threshold(path) == 0.61


def test_best_similarity_is_the_closest_document():
    documents = np.array([[1, 0], [0, 1]], dtype=np.float32)
    queries = np.array([[0.6, 0.8], [1, 0]], dtype=np.float32)
    assert best_similarities(queries, documents) == pytest.approx([0.8, 1.0])


def test_threshold_comes_from_real_questions_not_synthetic_ones():
    scores = {
        "simulated": np.linspace(0.7, 0.9, 101),
        "synthetic": np.linspace(0.8, 1.0, 101),
    }
    run = calibration(scores)
    assert run["calibrated_on"] == "simulated"
    assert run["threshold"] == run["percentiles"]["simulated"]["p2"]
    assert run["percentiles"]["synthetic"]["p2"] > run["threshold"]
