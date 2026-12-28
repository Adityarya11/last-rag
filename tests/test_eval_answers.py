import json
import time

import pytest

from lastrag.data import QA
from lastrag.eval_answers import (
    ALREADY_ASKED,
    MAX_QUESTIONS,
    eval_sample,
    evaluate,
    summarize_answers,
    token_f1,
)
from lastrag.llm import QuotaExhausted


def test_token_f1_on_a_worked_example():
    # shared: open, settings -> precision 2/3, recall 2/4
    score = token_f1("Open Settings now", "Open your Settings page")
    assert score == pytest.approx(2 * (2 / 3) * (2 / 4) / (2 / 3 + 2 / 4))


def test_token_f1_ignores_markers_case_punctuation_and_articles():
    assert token_f1("Open the Settings [S1].", "open settings") == 1.0


def test_token_f1_without_overlap_is_zero():
    assert token_f1("yes", "no") == 0.0


def row(**changes):
    """An answered question: 2 cited units, 1 supported, cites the gold article."""
    base = {
        "question": "q",
        "gate_refused": False,
        "not_covered": False,
        "markers": 4,
        "invalid": 1,
        "claims": 3,
        "uncited": 1,
        "supported": 1,
        "unsupported": 1,
        "unverified": 0,
        "cited_gold": True,
        "token_f1": 0.4,
        "trace": [
            {"stage": "retrieve", "ms": 100.0, "cache_hit": False, "model": None},
            {"stage": "generate", "ms": 900.0, "cache_hit": False, "model": "m"},
        ],
        "totals": {"ms": 1000.0, "paid_equiv_usd": 0.002},
    }
    return {**base, **changes}


def abstained(**changes):
    nothing = dict.fromkeys(
        ("markers", "invalid", "claims", "uncited", "supported", "unsupported"), 0
    )
    return row(**nothing, cited_gold=None, token_f1=None, **changes)


ROWS = [row(), abstained(gate_refused=True), abstained(not_covered=True)]


def test_each_rate_uses_its_own_denominator():
    metrics = summarize_answers(ROWS)["metrics"]
    assert metrics["gate_refusal_rate"]["mean"] == pytest.approx(1 / 3)
    assert metrics["not_covered_rate"]["mean"] == pytest.approx(1 / 2)
    assert metrics["invalid_citation_rate"]["mean"] == pytest.approx(1 / 4)
    assert metrics["uncited_unit_rate"]["mean"] == pytest.approx(1 / 3)
    assert metrics["supported_unit_rate"]["mean"] == pytest.approx(1 / 2)


def test_abstained_questions_do_not_count_against_cited_gold():
    gold = summarize_answers(ROWS)["metrics"]["cited_gold_rate"]
    assert (gold["mean"], gold["n"]) == (1.0, 1)


def test_question_with_a_cached_model_call_is_left_out_of_latency_and_cost():
    cached = row(
        trace=[{"stage": "generate", "ms": 0.1, "cache_hit": True, "model": "m"}],
        totals={"ms": 0.1, "paid_equiv_usd": 0.0},
    )
    summary = summarize_answers([row(), cached])
    assert summary["latency_ms"]["total"] == {"p50": 1000.0, "p95": 1000.0, "n": 1}
    assert summary["paid_equiv_usd_per_query"] == pytest.approx(0.002)


class FakePipeline:
    def __init__(self, fail_after=99):
        self.asked = []
        self.fail_after = fail_after

    def run(self, message, history, config, eval_mode):
        assert eval_mode
        if len(self.asked) == self.fail_after:
            raise QuotaExhausted("done")
        self.asked.append(message)
        yield "sources", {"sources": [{"id": "S1", "article_id": "gold"}]}
        unit = {"cites": ["S1"], "invalid": [], "connective": False, "uncited": False}
        answer = {"units": [unit], "abstained": False, "reason": None, "text": "a [S1]"}
        yield "answer", answer
        yield "verify", {"verdicts": [{"i": 0, "status": "supported"}]}
        totals = {"ms": 5.0, "paid_equiv_usd": 0.001}
        yield "done", {"trace": [], "totals": totals, "gate": {"best": 0.9}}


QUESTIONS = [QA(f"q{i}", "a", ("gold",)) for i in range(3)]


def test_quota_stop_keeps_finished_questions_and_a_rerun_resumes(tmp_path):
    path = tmp_path / "run.json"
    run, finished = evaluate(FakePipeline(fail_after=2), QUESTIONS, path, {})
    assert not finished and len(run["queries"]) == 2

    second = FakePipeline()
    run, finished = evaluate(second, QUESTIONS, path, {})
    assert finished and second.asked == ["q2"]
    assert [q["question"] for q in run["queries"]] == ["q0", "q1", "q2"]
    assert run["queries"][0]["cited_gold"]
    assert run["summary"]["metrics"]["cited_gold_rate"]["n"] == 3


def test_parallel_questions_are_saved_in_their_original_order(tmp_path):
    path = tmp_path / "run.json"
    run, finished = evaluate(FakePipeline(), QUESTIONS, path, {}, workers=3)
    assert finished
    assert [q["question"] for q in run["queries"]] == ["q0", "q1", "q2"]


class SlowFirstQuestion(FakePipeline):
    """q0 waits until another answer has been written to the run file."""

    def __init__(self, path):
        super().__init__()
        self.path = path
        self.saved_early = False

    def run(self, message, history, config, eval_mode):
        deadline = time.monotonic() + 5
        while message == "q0" and not self.saved_early and time.monotonic() < deadline:
            self.saved_early = self.path.exists()
            time.sleep(0.01)
        yield from super().run(message, history, config, eval_mode)


def test_an_answer_is_saved_while_a_slower_one_is_still_running(tmp_path):
    path = tmp_path / "run.json"
    pipeline = SlowFirstQuestion(path)
    evaluate(pipeline, QUESTIONS, path, {}, workers=2)
    assert pipeline.saved_early
    assert len(json.loads(path.read_text(encoding="utf-8"))["queries"]) == 3


def test_stop_message_is_printed_once_for_all_workers(tmp_path, capsys):
    path = tmp_path / "run.json"
    evaluate(FakePipeline(fail_after=0), QUESTIONS, path, {}, workers=3)
    assert capsys.readouterr().out.count("stopped:") == 1


def test_sample_is_capped_repeatable_and_starts_with_the_questions_already_asked():
    questions = [QA(f"q{i}", "a", ("gold",)) for i in range(200)]
    sample = eval_sample(questions)
    assert len({qa.question for qa in sample}) == MAX_QUESTIONS == 30
    assert sample[:ALREADY_ASKED] == questions[:ALREADY_ASKED]
    assert sample == eval_sample(questions)
    assert sample != questions[:MAX_QUESTIONS]
