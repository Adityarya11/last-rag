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

## Task 2: disk cache (2026-12-27)

- **Added:** `lastrag/cache.py`, one SQLite file with a table per namespace. Keys are sha256
  hashes that include the retrieval config name, so a BM25 question can never be answered from a
  dense entry.
- **Why SQLite:** it is in the standard library, survives restarts and copes with FastAPI's
  threads through one lock.
- Vectors are stored as base64 float32, which is exact (a test checks it bit for bit).

## Task 3: Gemini client (2026-12-27)

- **Added:** `lastrag/llm.py`: cached `complete` and `stream`, a yes/no `decide`, a per-model rate
  limit, retries, and the paid-equivalent price table (checked 2026-12-27).
- **Didn't match the plan:** the plan expected 429s. The live API gave something else:
  `gemini-4-hydrogen` returned 503 "high demand" or hung until the connection dropped. Those now
  raise `ModelUnavailable` and are retried and handled the same way as a rate limit.
- **Changed:** the rate limit counts calls in the last 60 seconds. Fixed spacing at 10 calls a
  minute would add up to 6 seconds to a chat turn without saving any quota.
- A stream is retried only before its first token. After that, a retry would show the reader a
  second, different answer.

## Task 4: labelled sources (2026-12-27)

- **Added:** `Retriever.sources()` returns S1..S5 (best chunk of each of the top 5 articles), the
  best dense similarity for the gate, and timings for the `embed` and `retrieve` stages.
- **Checked:** on 6 real questions, the article order matches the measured `search()` for all five
  configs (dense, bm25, rrf, +minilm, +bge), so what the app shows is what was evaluated.
- **Choice:** BM25 and RRF hits also show cosine similarity as their score, looked up for just the
  final chunks. One score with one meaning is easier to read than a BM25 number beside a cosine.

## Task 6: prompt and citation parser (2026-12-27)

- **Added:** `lastrag/answer.py`: the grounded prompt (`v1`) and `parse_units`, which splits an
  answer into sentences and list steps, each with its citations. Pure code, no model.
- **Handled:** markers before or after the full stop, `[S1, S3]` lists, markers for sources that
  don't exist (removed and counted), `1.` list markers, and "e.g." not ending a sentence.
- **Choice:** a sentence that tried to cite in the wrong format (`[1]`, `(S2)`) counts as uncited
  even when it is short, so format mistakes show up in the numbers.

## Task 7: verify and highlight (2026-12-27)

- **Added:** `lastrag/verify.py`. One flash-lite call judges every cited sentence of an answer.
  If that call fails, `gemini-decision-1` answers yes/no per sentence. If both fail, the sentences
  are marked unverified and the answer still shows.
- **Added:** `highlight` finds the closest sentence in the cited chunk with the local embedding
  model. All sentences of an answer share two GPU batches, instead of two passes per sentence.
- **Limit:** the verifier is an LLM and was not checked against human labels.

## Task 1: headline configs re-measured (2026-12-28)

- **Did:** ran dense, bm25, rrf, +minilm and +bge on both sets in one session, on mains power, at
  commit `2d15f5a`. Runs: `runs/retrieval/<set>/`.
- **Result:** all metrics and all top-5 lists are identical to the stored ones. Median latency on
  ExpertWritten: bm25 11 ms, dense 110, rrf 138, +minilm 384, +bge 896.
- **Didn't work first time:** a disk scan I started overlapped the ExpertWritten +bge and +minilm
  runs, so those two were repeated.
- **Also:** `git_sha()` now ignores `runs/`. Without that, saving one run marked the next `-dirty`.

## Task 5: abstain gate (2026-12-28)

- **Added:** `lastrag/gate.py` and 30 off-topic questions in `evalsets/offtopic.json`. If the
  closest passage is less similar than a threshold, the app refuses without calling a model.
- **Didn't work:** the planned threshold, the 2nd percentile of the 6,221 Synthetic questions
  (0.825). It refused 105 of 200 ExpertWritten and 132 of 200 Simulated questions, all answerable.
  Synthetic questions were written by a model from the articles, so they reuse the articles' words.
  Real users don't.
- **Works:** the same percentile taken over the Simulated questions (0.734). On the held-out
  ExpertWritten set it refuses 1 of 200 real questions, and it catches 27 of 30 off-topic ones.
  Run: `runs/gate/threshold.json`.
- **Let through:** Shopify product variants, income taxes, and Facebook ads. All three sound like
  things Wix has articles about. The model can still answer NOT_COVERED for them.
- **Limit:** the threshold rests on 200 questions, so its 2nd percentile is set by about 4 of them.
- **Faster than planned:** scoring all questions with one matrix product takes under a minute. The
  plan expected 15 minutes. The scores match the live retriever to within 0.006.

## Task 8: pipeline (2026-12-28)

- **Added:** `lastrag/pipeline.py`. `Pipeline.run()` yields events (stage, sources, token, answer,
  verify, done). The UI and the eval both use this one function.
- **Cached answers replay as a stream**, with every stage marked as a cache hit. The entry keeps its
  own sources, so the citations always point at the passages the answer was written from.
- **Never cached:** errors, half-finished streams, and answers whose claims could not be checked.
- **When Gemini is busy** (live app only): the question goes to flash-lite and the trace names the
  model used. The busy model is skipped for 5 minutes, so each question doesn't wait for a timeout.
- **NOT_COVERED** never flashes on screen: tokens are held back while they could still turn into it.

## Task 9: API server (2026-12-28)

- **Added:** `lastrag/server.py` (FastAPI). `POST /api/chat` streams the pipeline's events; the other
  routes serve options, examples, results and cache control. It binds to 127.0.0.1 only.
- **Checked live:** a new question streams a cited answer; the same question again takes under
  1 ms, all from cache; "butter chicken" is refused with zero model calls; a follow-up is
  rewritten; bm25, rrf, bge and minilm each change the sources.
- **Seen live:** hydrogen timed out on one question and flash-lite answered instead, as designed.
- The first question with a reranker is slow, because that is when its model loads.

## Task 12: chat page (2026-12-28)

- **Added:** `frontend/` (Vite, React, TypeScript, Tailwind). The chat streams the answer, shows
  citation chips and a check mark per sentence, highlights the source passage on click, and draws
  the trace as a waterfall.
- **npm, not pnpm:** pnpm isn't installed on this machine and npm is. Build with
  `npm --prefix frontend run build`.
- **Watch out:** Python counts characters, JavaScript counts UTF-16 units. One emoji in an article
  would shift every highlight after it, so the UI cuts the text by character.
- **Checked** in headless Chrome against a scripted stand-in for the pipeline: welcome, streaming, cited answer, highlight, all-from-cache,
  refusal, mid-stream error and settings, at 1440 and 1180 pixels wide.

## Task 11: cache benchmark (2026-12-28)

- **Added:** `lastrag/bench_cache.py`, results in `runs/cache/bench.json`.
- **Search, 400 questions (p50):** embedding 100 ms cold, 0.03 ms cached. Search 50 ms cold,
  0.04 ms cached.
- **Whole answer, only 7 questions:** 172 s cold, 0.17 ms cached. The cold time is Google's queue
  that night, not this app. The cached time leaves out the replayed token stream.

## Task 10: answer evaluation (2026-12-28, not finished)

- **Added:** `lastrag/eval_answers.py`. It works on four questions at once, saves each answer as it
  finishes, and continues from the saved file when rerun.
- **What stopped it:** the free tier allows 20 `gemini-4-hydrogen` calls a day. 7 of 200 questions are
  done (`runs/answers/expertwritten/`). At that rate the rest takes about 10 days.
- **What I noticed:** 3 of the 7 were declined although a correct article was among the sources. The
  model gets only the best section of each article. A one-off check, not a stored run: for 166
  questions with a correct article in the sources, the section sent has a median 47% of the words in
  the expert's answer, and the whole article has 81%. So the missing text is often in the same article.
- **Next:** try sending neighbouring sections before spending 10 days of quota on this version.

## Task 13: results and how-it-works pages (2026-12-28)

- **Added:** both pages. All numbers come from `/api/results`, which reads `runs/`.
- **Fixed on the way:** 4 answers gave "claims supported 1.000 [1.00, 1.00]", which looks certain and
  isn't. The page now says when a run is partial.
- **Real backend check:** new question, highlight, follow-up, cached repeat (0.4 ms), off-topic
  refusal with no model call, and all five search settings.

## Task 14: report and README (2026-12-28)

- **Added:** `reports/rag_app.md` and a new README. The result tables were filled in from `runs/` by a
  script, not typed.
- **Open:** the answer evaluation.

## After the plan: neighbouring sections and fixes (2026-12-28)

- **Neighbouring sections:** each source is now the best section plus the one before and after it.
  A one-off check on 166 ExpertWritten questions (not a stored run), median share of the expert's
  words that reach the model:

  | Sent | Share | Text sent |
  |---|---|---|
  | best section only | 47% | 3,300 characters |
  | one either side (chosen) | 63% | 7,600 |
  | two either side | 70% | 10,800 |
  | whole article | 80% | 17,400 |

  Article ranking and gate scores did not change. Search went from 50 to 60 ms (`runs/cache/bench.json`).
- **The answer evaluation is capped at 60 questions** to stay on the free tier (20 calls a day). The
  sample is the 7 already asked plus 53 at random, because WixQA is ordered by phrasing. Old answers
  stay in the `v1` file; new ones go to `v2`.
- **Gate:** the Simulated cut-off stays. The report gives false refusals on ExpertWritten only.
- **Small fixes:** suggested questions skip ones the app declined; a missing API key is named in the
  chat; the backup claim checker's calls are all counted; the quota stop message prints once.
- **Follow-up after a failed answer:** checking the missing-key message in the browser showed that a
  question whose answer failed was left out of the chat history, so "and how long does that take?" was
  refused as off-topic. The question is now kept; asking the same question again is still a plain
  retry. Checked in the browser with no key: the follow-up is searched together with the question
  before it.
- **First batch of the 60 (2026-12-28):** 13 answers saved before the daily limit of 20 stopped the run, so
  about 7 calls gave no answer. Why isn't known: failed attempts were not logged. They are now, with the
  model, the attempt, the time and the error code, so the next batch can show it. The other 47 need three
  more days at 20 answers a day, or four at 13. No quality numbers are quoted until the 60 are done.

## Answer evaluation finished, on 30 questions (2026-12-28)

- **Cap lowered from 60 to 30**, so the run ends in one day. The 18 answers already saved were all
  inside the new sample (7 asked before plus 23 at random, seed 0), so none were wasted.
- **Results** (`runs/answers/expertwritten/dense__section__html__gemini-4-hydrogen__v2.json`): gate
  refused 2 of 30; the model declined 2 of 28; 23 of 26 answers cite a correct article (88.5%
  [73.1, 100]); 184 of 187 claims supported by the checker (mean per answer 97.8% [95.2, 100],
  checker not validated against humans); 0 of 219 citations invalid; token F1 0.527 [0.471, 0.585].
- **Gate, batch vs live:** the batch check refuses 1 of 200, the live run refused 2 of 30. The tablet
  question is refused both ways (0.7322 batch, 0.7340 live, cut-off 0.73409). The chargeback question
  passed the batch at 0.7341 and failed live at 0.7316. Likely batch vs one-at-a-time bf16
  embedding differences; not tested further. That refusal is arguably right (one customer's case).
- **What didn't work:** the free tier was the bottleneck all day. The log shows many 503 "overloaded"
  replies and 300-second timeouts; the last question took an extra rerun. Generation median 91 s,
  p95 195 s; the other stages together about 2 s.
- **Cache timing** (`runs/cache/bench.json`): a whole answer replayed from cache takes 0.22 ms median
  (n=30), against 90 s the first time. Embedding 104 ms to 0.04 ms, search 59 ms to 0.06 ms (n=400).
- **Fixed on the way:** API clients were created by whichever worker thread came first, and another
  thread could see the list half-built and report every key as spent. They are now created once,
  under a lock.

