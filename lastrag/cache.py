"""One SQLite file that remembers every slow or paid step between runs."""

from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

import numpy as np

CACHE_PATH = Path(__file__).resolve().parent.parent / "cache" / "lastrag.sqlite"
NAMESPACES = ("query_embedding", "retrieval", "llm", "answer", "highlight")


def make_key(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


def normalise_question(q: str) -> str:
    """Lowercase, single spaces, no closing punctuation."""
    return " ".join(q.lower().split()).rstrip("?.! ")


def _check(ns: str) -> None:
    # the name goes into the SQL text, so only the fixed list is allowed
    if ns not in NAMESPACES:
        raise ValueError(
            f"unknown cache namespace {ns!r}, expected one of {NAMESPACES}"
        )


class Cache:
    def __init__(self, path: Path = CACHE_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        # FastAPI calls from several threads: one connection, guarded by the lock
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._counts = {}
        for ns in NAMESPACES:
            self._db.execute(
                f"CREATE TABLE IF NOT EXISTS {ns} (key TEXT PRIMARY KEY, value TEXT)"
            )
            self._counts[ns] = {"hits": 0, "misses": 0}
        self._db.commit()

    def get(self, ns: str, key: str) -> Any | None:
        _check(ns)
        with self._lock:
            query = f"SELECT value FROM {ns} WHERE key = ?"
            row = self._db.execute(query, (key,)).fetchone()
            self._counts[ns]["misses" if row is None else "hits"] += 1
        return None if row is None else json.loads(row[0])

    def put(self, ns: str, key: str, value: Any) -> None:
        _check(ns)
        with self._lock:
            self._db.execute(
                f"INSERT OR REPLACE INTO {ns} VALUES (?, ?)", (key, json.dumps(value))
            )
            self._db.commit()

    def get_vector(self, ns: str, key: str) -> np.ndarray | None:
        value = self.get(ns, key)
        if value is None:
            return None
        return np.frombuffer(base64.b64decode(value), dtype=np.float32)

    def put_vector(self, ns: str, key: str, vector: np.ndarray) -> None:
        data = vector.astype(np.float32).tobytes()
        self.put(ns, key, base64.b64encode(data).decode())

    def clear(self, ns: str | None = None) -> None:
        """Empty one namespace, or all of them."""
        if ns is not None:
            _check(ns)
        targets = NAMESPACES if ns is None else (ns,)
        with self._lock:
            for name in targets:
                self._db.execute(f"DELETE FROM {name}")
            self._db.commit()

    def stats(self) -> dict[str, dict]:
        """Rows on disk, and hits and misses since this process started."""
        out = {}
        with self._lock:
            for ns in NAMESPACES:
                rows = self._db.execute(f"SELECT COUNT(*) FROM {ns}").fetchone()[0]
                out[ns] = {"rows": rows, **self._counts[ns]}
        return out

    def close(self) -> None:
        self._db.close()
