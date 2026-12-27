# The local RAG app: what was measured

Dense search over 6,221 Wix articles, `gemini-4-hydrogen` for answers, `gemini-3.5-flash-lite` for
checking claims and rewriting follow-ups. Everything but Gemini runs on an RTX 3050 laptop.
Retrieval experiments are in [`retrieval_baselines.md`](retrieval_baselines.md).

## Refusing off-topic questions

Source: `runs/gate/threshold.json`. The app refuses when the closest passage scores below
0.734, the 2nd percentile of the 200 Simulated questions.

| Questions | Refused |
|---|---|
| ExpertWritten, not used for tuning | 1 of 200 |
| Simulated, used for tuning | 4 of 200 |
| Off-topic, written for this project | 27 of 30 |

The spec wanted the cut-off to come from the Synthetic questions. Those were written by a model from
the articles, so they score unusually high: the same rule would have refused
105 of 200 ExpertWritten and 132 of 200 Simulated questions.

## Caching

Source: `runs/cache/bench.json`. Median times.

| Step | First time | Repeated | Questions |
|---|---|---|---|
| Embed the question | 100 ms | 0.03 ms | 400 |
| Search | 50 ms | 0.04 ms | 400 |
| Whole answer | 172 s | 0.17 ms | 7 |

First-time answers come from the answer run below, so they include Google's queue on 2026-12-28.
Repeated answers leave out the replayed text stream.

## Answers: partial, no conclusions yet

Source: `runs/answers/expertwritten/`. The free tier allows 20 `gemini-4-hydrogen` calls a day, so the
run stopped at 7 of 200 ExpertWritten questions. Simulated not run: free-tier quota.

These numbers show that the harness works. They say little about quality:

| Metric | Value | Questions |
|---|---|---|
| Model declined ("not covered") | 0.43 [0.14, 0.86] | 7 |
| Answers citing a correct article | 0.75 [0.25, 1.00] | 4 |
| Cited sentences judged supported | 1.00 | 4 |
| Word overlap with the expert (F1) | 0.39 [0.20, 0.62] | 4 |

At paid prices a question would cost about $0.0048, checking included.

All three declined questions had a correct article among their sources. The model sees only the best
section of each article, and in at least one case that section was the introduction without the steps.
Sending neighbouring sections is the first thing to try next, and it needs a fresh answer run.

To continue after a daily reset (midnight Pacific), run
`uv run --no-sync python -m lastrag.eval_answers --set expertwritten`. Finished questions are kept.

## Limits

- The claim checker is a model and was not compared with human labels.
- Rewriting follow-ups was tried by hand, not measured.
- The 30 off-topic questions were written for this project, and three got through.
- When the answering model is busy or over quota, the live app answers with `gemini-3.5-flash-lite`.
  The evaluation never does.
- All local times come from one laptop.
