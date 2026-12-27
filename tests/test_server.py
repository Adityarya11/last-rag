import json

import pytest
from fastapi.testclient import TestClient

from lastrag import server
from lastrag.cache import Cache


class FakePipeline:
    def __init__(self, events):
        self.events = events
        self.calls = []

    def run(self, message, history, config):
        self.calls.append((message, history, config))
        for event in self.events:
            if isinstance(event, Exception):
                raise event
            yield event


EVENTS = [
    ("stage", {"stage": "embed"}),
    ("sources", {"sources": []}),
    ("token", {"text": "Click\nSave é"}),
    ("done", {"trace": [], "totals": {}}),
]


@pytest.fixture
def client(tmp_path, monkeypatch):
    # TestClient without "with" skips the lifespan, so no model is loaded
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-key")
    server.app.state.cache = Cache(tmp_path / "test.sqlite")
    server.app.state.pipeline = FakePipeline(EVENTS)
    server.app.state.ready = True
    return TestClient(server.app)


def read_events(response):
    events = []
    for block in response.text.strip().split("\n\n"):
        name, data = block.split("\n", 1)
        events.append((name.removeprefix("event: "), json.loads(data[len("data: ") :])))
    return events


def test_health_reports_the_key_without_showing_it(client):
    response = client.get("/api/health")
    assert response.json() == {"ready": True, "key_present": True}
    assert "super-secret-key" not in response.text


def test_chat_streams_the_pipeline_events_in_order(client):
    response = client.post("/api/chat", json={"message": "hi"})
    assert response.headers["content-type"].startswith("text/event-stream")
    assert read_events(response) == EVENTS


def test_chat_passes_history_and_toggles_to_the_pipeline(client):
    history = [{"role": "user", "text": "first"}]
    body = {"message": "hi", "history": history, "config": {"method": "bm25"}}
    client.post("/api/chat", json=body)
    message, passed, config = server.app.state.pipeline.calls[0]
    assert (message, passed) == ("hi", history)
    assert config.method == "bm25" and config.reranker == "off"


def test_blank_message_is_rejected(client):
    assert client.post("/api/chat", json={"message": "  "}).status_code == 422


def test_reranker_on_bm25_is_rejected(client):
    config = {"method": "bm25", "reranker": "bge"}
    response = client.post("/api/chat", json={"message": "hi", "config": config})
    assert response.status_code == 422


def test_crash_in_the_pipeline_ends_the_stream_with_an_error_event(client):
    server.app.state.pipeline = FakePipeline([EVENTS[0], RuntimeError("secret path")])
    events = read_events(client.post("/api/chat", json={"message": "hi"}))
    assert [name for name, _ in events] == ["stage", "error"]
    assert "secret path" not in events[-1][1]["message"]


def test_clearing_an_unknown_namespace_is_rejected(client):
    response = client.post("/api/cache/clear", json={"namespace": "nope"})
    assert response.status_code == 422


def test_clear_one_namespace_then_all(client):
    cache = server.app.state.cache
    cache.put("llm", "k", 1)
    cache.put("answer", "k", 1)
    stats = client.post("/api/cache/clear", json={"namespace": "llm"}).json()
    assert (stats["llm"]["rows"], stats["answer"]["rows"]) == (0, 1)
    stats = client.post("/api/cache/clear", json={"namespace": "all"}).json()
    assert stats["answer"]["rows"] == 0


def test_options_carry_the_recall_measured_in_the_run_files(client):
    options = client.get("/api/options").json()
    dense = next(o for o in options["retrievers"] if o["name"] == "dense|section|html")
    path = server.RUNS / "retrieval/expertwritten/dense__section__html.json"
    stored = json.loads(path.read_text(encoding="utf-8"))["metrics"]["recall_any@5"]
    assert dense["measured"]["expertwritten"]["recall_any@5"] == stored
    assert options["defaults"]["method"] == "dense"


def test_results_are_null_for_runs_that_do_not_exist_yet(client, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "RUNS", tmp_path)
    results = client.get("/api/results").json()
    assert results["gate"] is None and results["cache"] is None
    assert results["answers"] == {} and results["retrieval"] == []
