# Build notes: the local RAG app

One entry per plan task (`docs/plans/2026-12-27-rag-app.md`): what was added, what worked, what
didn't, and why. Numbers name the run file they come from.

## Task 0: branch and cleanup (2026-12-27)

- **Added:** branch `feat/rag-app`; `runs/` is now committed (8.6 MB); `google-genai` 3.12.0;
  pytest and ruff moved to the dev group.
- **Fixed:** `RetrieverConfig(method="bm25", reranker="bge")` used to run dense + bge under a
  BM25 label, because `search()` always reranks dense candidates. It now raises `ValueError`.
- **Fixed:** `rerank.py` loaded torch at import time, so any import of `lastrag.retrieve` paid
  for it. It now loads on first use, the way `embed.py` already did.
- **Didn't work first time:** a plain `uv sync` wanted to remove the hand-installed Jupyter
  packages. Use `uv sync --inexact`, which only adds.
