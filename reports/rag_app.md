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
| Off-topic, written for this project | 27 of 30 |

False refusals are given on ExpertWritten only. The cut-off was set on Simulated, so its rate there is
fixed by the method and says nothing.

The first plan took the cut-off from the Synthetic questions. Those were written by a model from
the articles, so they score unusually high: the same rule would have refused
105 of 200 ExpertWritten questions.

## Caching

Source: `runs/cache/bench.json`. Median times.

| Step | First time | Repeated | Questions |
|---|---|---|---|
| Embed the question | 108 ms | 0.04 ms | 400 |
| Search | 60 ms | 0.06 ms | 400 |

The time for a whole answer will be added when the answer run below is finished.

## Answers: capped at 60 questions, not finished

**The evaluation covers 60 of the 200 ExpertWritten questions, not all of them.** The free tier allows
20 `gemini-4-hydrogen` calls a day, so 200 would take ten days. With 60, the intervals will be
nearly twice as wide as with 200. Simulated is not run, for the same reason.

The 60 are the seven questions an earlier version had already been asked, plus 53 drawn at random
with a fixed seed. WixQA is ordered by phrasing, so its first 60 would be a skewed sample.

There are no results for the current version yet. They will be in `runs/answers/expertwritten/`, in the
file ending in `v2`.

The file ending in `v1` holds seven answers from before the app sent neighbouring sections. Three of
them were declined although a correct article was among the sources, which is why each source now
includes the section before and after its best one.

To continue after a daily reset (midnight Pacific, 13:30 in India), run
`uv run --no-sync python -m lastrag.eval_answers --set expertwritten`. Finished questions are kept.
Questions asked in the app use the same 20 calls.

## Limits

- Answers are measured on 60 questions, because of the free tier.
- The claim checker is a model and was not compared with human labels.
- Rewriting follow-ups was tried by hand, not measured.
- The 30 off-topic questions were written for this project, and three got through.
- When the answering model is busy or over quota, the live app answers with `gemini-3.5-flash-lite`.
  The evaluation never does.
- All local times come from one laptop.
