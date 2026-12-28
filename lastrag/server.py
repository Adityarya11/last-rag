"""The local web app: JSON endpoints, a streaming chat endpoint and the built UI."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterator
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Literal

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator

from . import embed
from .answer import PROMPT_VERSION
from .cache import NAMESPACES, Cache
from .data import load_qa
from .evaluate import EVAL_SETS
from .gate import load_threshold
from .llm import FLASH_LITE, HYDROGEN, LLM, PRICES, PRICES_CHECKED
from .pipeline import ChatConfig, Pipeline
from .retrieve import Retriever, RetrieverConfig

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
DIST = ROOT / "frontend" / "dist"
HOST = "127.0.0.1"
PORT = 8000
DEV_ORIGIN = "http://localhost:5173"
LIVE_TIMEOUT_SECONDS = 20.0  # after this a waiting reader is better off with flash-lite
EXAMPLES = 8
EXAMPLE_CHARS = 90  # longer questions do not fit a suggestion chip

RETRIEVERS = (
    RetrieverConfig(),
    RetrieverConfig(method="bm25"),
    RetrieverConfig(method="rrf"),
    RetrieverConfig(reranker="minilm"),
    RetrieverConfig(reranker="bge"),
)

log = logging.getLogger("lastrag")


@lru_cache
def get_retriever(config: RetrieverConfig) -> Retriever:
    return Retriever(config)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    app.state.cache = Cache()
    # one attempt: in a live chat, switching model beats waiting for a retry
    llm = LLM(cache=app.state.cache, attempts=1, timeout_seconds=LIVE_TIMEOUT_SECONDS)
    app.state.pipeline = Pipeline(
        get_retriever, llm, app.state.cache, embed, load_threshold()
    )
    # loads the model and opens the index, so the first question is not slow
    get_retriever(RetrieverConfig()).sources("warm up", None)
    app.state.ready = True
    yield
    app.state.cache.close()


app = FastAPI(title="last-rag", lifespan=lifespan)
app.state.ready = False
app.add_middleware(
    CORSMiddleware,
    allow_origins=[DEV_ORIGIN],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    text: str


class ConfigBody(BaseModel):
    method: Literal["dense", "bm25", "rrf"] = "dense"
    reranker: Literal["off", "minilm", "bge"] = "off"
    answer_model: Literal["gemini-4-hydrogen", "gemini-3.5-flash-lite"] = HYDROGEN
    use_cache: bool = True


class ChatBody(BaseModel):
    message: str
    history: list[Message] = []
    config: ConfigBody = ConfigBody()

    @field_validator("message")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message is empty")
        return value.strip()


class ClearBody(BaseModel):
    namespace: str


@app.get("/api/health")
def health() -> dict:
    key_present = bool(os.environ.get("GEMINI_API_KEY"))
    return {"ready": app.state.ready, "key_present": key_present}


@app.get("/api/options")
def options() -> dict:
    retrievers = []
    for config in RETRIEVERS:
        measured = {}
        for qa_set in EVAL_SETS:
            measured[qa_set] = _retrieval_summary(config, qa_set)
        retrievers.append(
            {
                "name": config.name,
                "method": config.method,
                "reranker": config.reranker,
                "measured": measured,
            }
        )
    return {
        "retrievers": retrievers,
        "models": [HYDROGEN, FLASH_LITE],
        "defaults": ConfigBody().model_dump(),
        "prices": {"per_million_tokens": PRICES, "checked": PRICES_CHECKED},
    }


@app.get("/api/examples")
def examples() -> list[str]:
    """Suggestions: questions the app answered well, then ones it was not asked yet."""
    asked = {}
    # oldest version first, so a newer outcome replaces an older one
    for path in sorted((RUNS / "answers" / "expertwritten").glob("*.json")):
        for row in _read_json(path)["queries"]:
            asked[row["question"]] = row
    good = []
    untried = []
    for qa in load_qa("expertwritten"):
        if len(qa.question) > EXAMPLE_CHARS:
            continue
        if qa.question not in asked:
            untried.append(qa.question)
        elif asked[qa.question]["cited_gold"]:
            good.append(qa.question)
    return (good + untried)[:EXAMPLES]


@app.post("/api/chat")
def chat(body: ChatBody) -> StreamingResponse:
    config = ChatConfig(**body.config.model_dump())
    try:
        RetrieverConfig(method=config.method, reranker=config.reranker)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    history = [message.model_dump() for message in body.history]
    # a plain generator: Starlette runs it in a thread, so the server stays responsive
    events = _event_stream(body.message, history, config)
    return StreamingResponse(events, media_type="text/event-stream")


def _event_stream(
    message: str, history: list[dict], config: ChatConfig
) -> Iterator[str]:
    try:
        for name, data in app.state.pipeline.run(message, history, config):
            yield _sse(name, data)
    except Exception:
        # the response has already started, so an error can only be sent as an event
        log.exception("chat failed")
        error = {"stage": "server", "message": "Something broke; see the server log."}
        yield _sse("error", error)


def _sse(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


@app.get("/api/results")
def results() -> dict:
    retrieval = []
    for qa_set in EVAL_SETS:
        for config in RETRIEVERS:
            summary = _retrieval_summary(config, qa_set)
            if summary:
                retrieval.append({"name": config.name, "qa_set": qa_set, **summary})
    answers = {}
    for qa_set in EVAL_SETS:
        run = _answer_run(qa_set)
        if run:
            del run["queries"]
            answers[qa_set] = run
    return {
        "retrieval": retrieval,
        "answers": answers,
        "gate": _read_json(RUNS / "gate" / "threshold.json"),
        "cache": _read_json(RUNS / "cache" / "bench.json"),
    }


@app.get("/api/cache/stats")
def cache_stats() -> dict:
    return app.state.cache.stats()


@app.post("/api/cache/clear")
def cache_clear(body: ClearBody) -> dict:
    if body.namespace not in ("all", *NAMESPACES):
        raise HTTPException(422, f"unknown namespace {body.namespace!r}")
    app.state.cache.clear(None if body.namespace == "all" else body.namespace)
    return app.state.cache.stats()


def _answer_run(qa_set: str) -> dict | None:
    """The answer run of the current version; older files are kept as history."""
    paths = list((RUNS / "answers" / qa_set).glob(f"*__{PROMPT_VERSION}.json"))
    return _read_json(paths[0]) if paths else None


def _retrieval_summary(config: RetrieverConfig, qa_set: str) -> dict | None:
    file_name = config.name.replace("|", "__") + ".json"
    run = _read_json(RUNS / "retrieval" / qa_set / file_name)
    if run is None:
        return None
    return {
        **run["metrics"],
        "latency_ms": run["latency_ms"],
        "git": run["git"],
        "created": run["created"],
    }


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


# mounted last, so /api routes win
if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="ui")


def main() -> None:
    uvicorn.run(app, host=HOST, port=PORT)


if __name__ == "__main__":
    main()
