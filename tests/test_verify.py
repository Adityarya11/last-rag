import json

import numpy as np
import pytest

from lastrag.answer import parse_units
from lastrag.cache import Cache
from lastrag.llm import LLMResult, QuotaExhausted, RateLimited
from lastrag.schema import Source
from lastrag.verify import highlight, split_sentences, verify

SOURCES = [
    Source("S1", "a:0", "a", "Domains", "u", "Open Settings. Click Domains.", 0.8),
    Source("S2", "b:0", "b", "Billing", "u", "Plans renew every year.", 0.7),
]
IDS = {"S1", "S2"}


class FakeLLM:
    def __init__(self, reply, decision=None):
        self.reply = reply
        self.decision = decision
        self.prompts = []
        self.decided = []

    def complete(self, model, system, prompt, **kwargs):
        self.prompts.append(prompt)
        if isinstance(self.reply, Exception):
            raise self.reply
        text = self.reply if isinstance(self.reply, str) else json.dumps(self.reply)
        return LLMResult(text, model, 50, 10, 0, 12.0, False, 0.001)

    def decide(self, question, context):
        self.decided.append((question, context))
        return self.decision


def units(answer):
    return parse_units(answer, IDS)


def test_only_cited_units_are_sent_and_judged():
    llm = FakeLLM([{"i": 1, "supported": True}])
    answer = units("To do this:\nOpen Settings first [S1].\nThis one has no source.")
    verdicts, trace = verify(answer, SOURCES, llm)
    assert [(v.i, v.status) for v in verdicts] == [(1, "supported")]
    assert "Open Settings first" in llm.prompts[0]
    assert "no source" not in llm.prompts[0]
    assert "Plans renew" not in llm.prompts[0]  # S2 was never cited
    assert (trace.stage, trace.input_tokens, trace.output_tokens) == ("verify", 50, 10)


def test_unsupported_claim_is_reported():
    llm = FakeLLM([{"i": 0, "supported": False}])
    verdicts, _ = verify(units("Plans renew monthly [S2]."), SOURCES, llm)
    assert verdicts[0].status == "unsupported" and verdicts[0].source == "S2"


def test_one_malformed_entry_leaves_only_that_unit_unverified():
    llm = FakeLLM([{"i": 0, "supported": "maybe"}, {"i": 1, "supported": True}])
    answer = units("Open Settings first [S1].\nPlans renew every year [S2].")
    verdicts, _ = verify(answer, SOURCES, llm)
    assert [v.status for v in verdicts] == ["unverified", "supported"]


def test_broken_json_leaves_everything_unverified():
    verdicts, _ = verify(units("Plans renew yearly [S2]."), SOURCES, FakeLLM("oops"))
    assert [v.status for v in verdicts] == ["unverified"]


def test_rate_limit_falls_back_to_the_decision_model():
    llm = FakeLLM(RateLimited("busy"), decision=True)
    verdicts, trace = verify(units("Plans renew yearly [S2]."), SOURCES, llm)
    assert verdicts[0].status == "supported"
    assert trace.model == "gemini-decision-1"
    question, context = llm.decided[0]
    assert "Plans renew yearly" in question and "Plans renew every year" in context


def test_fallback_counts_one_call_per_claim():
    llm = FakeLLM(RateLimited("busy"), decision=True)
    answer = units("Open Settings first [S1].\nPlans renew every year [S2].")
    _, trace = verify(answer, SOURCES, llm)
    assert trace.calls == len(llm.decided) == 2


def test_both_models_failing_leaves_units_unverified():
    llm = FakeLLM(RateLimited("busy"), decision=None)
    verdicts, _ = verify(units("Plans renew yearly [S2]."), SOURCES, llm)
    assert verdicts[0].status == "unverified"


def test_eval_mode_lets_the_quota_error_through():
    llm = FakeLLM(QuotaExhausted("done"), decision=True)
    with pytest.raises(QuotaExhausted):
        verify(units("Plans renew [S2]."), SOURCES, llm, allow_fallback=False)
    assert llm.decided == []


def test_no_cited_units_means_no_call():
    llm = FakeLLM([])
    verdicts, trace = verify(units("Here's how"), SOURCES, llm)
    assert verdicts == [] and trace is None and llm.prompts == []


def test_sentence_spans_index_the_original_text():
    text = "## Domains\n1. Open Settings. Then wait.\n\n- Click Save"
    pieces = [text[start:end] for start, end in split_sentences(text)]
    assert pieces == ["## Domains", "1. Open Settings.", "Then wait.", "- Click Save"]


class FakeEmbedder:
    """Scores a sentence by how many words it shares with the vocabulary slots."""

    words = ("settings", "domains", "year")

    def __init__(self):
        self.batches = 0

    def _embed(self, texts):
        self.batches += 1
        rows = [[float(w in t.lower()) for w in self.words] for t in texts]
        return np.array(rows, dtype=np.float32)

    embed_queries = _embed
    embed_passages = _embed


@pytest.fixture
def cache(tmp_path):
    return Cache(tmp_path / "test.sqlite")


def test_highlight_picks_the_closest_sentence(cache):
    text = SOURCES[0].text
    spans, hits = highlight([("Go to Domains", text)], FakeEmbedder(), cache)
    start, end = spans[0]
    assert text[start:end] == "Click Domains."
    assert hits == 0


def test_highlight_is_not_computed_twice(cache):
    embedder = FakeEmbedder()
    pairs = [("Go to Domains", SOURCES[0].text), ("Every year", SOURCES[1].text)]
    first, _ = highlight(pairs, embedder, cache)
    batches = embedder.batches
    second, hits = highlight(pairs, embedder, cache)
    assert second == first and hits == 2
    assert embedder.batches == batches
