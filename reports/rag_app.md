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
| Embed the question | 104 ms | 0.04 ms | 400 |
| Search | 59 ms | 0.06 ms | 400 |
| Whole answer | 90 s | 0.22 ms | 30 |

The first-time whole-answer figure is the answer run's own time, so it includes that day's queue at
the free tier (see below). The repeated time leaves out replaying the token stream.

## Answers: 30 questions

Source: `runs/answers/expertwritten/dense__section__html__gemini-4-hydrogen__v2.json`.

**The evaluation covers 30 of the 200 ExpertWritten questions.** The free tier is slow and limited,
so the cap went from 60 to 30 to finish in a day; the intervals are wide because of it.
Simulated not run: free-tier quota. The 30 are the seven questions an earlier version had already been asked (the first seven in
the dataset), plus 23 drawn at random with a fixed seed. WixQA is ordered by phrasing, so its first
30 would be a skewed sample. Intervals are 95% bootstrap.

| Measure | Result | Count |
|---|---|---|
| Refused by the gate | 6.7% [0, 16.7] | 2 of 30 |
| Declined by the model | 7.1% [0, 17.9] | 2 of 28 past the gate |
| Answers citing a correct article | 88.5% [73.1, 100] | 23 of 26 answered |
| Claims the checker found supported, mean per answer | 97.8% [95.2, 100] | 184 of 187 claims |
| Citations to a source that wasn't given | 0% | 0 of 219 |
| Claims with no citation | 0% | 0 of 187 |
| Token F1 against the expert answer | 0.527 [0.471, 0.585] | 26 answers |

The supported-claim rate comes from a `gemini-3.5-flash-lite` checker that was never compared with
human labels. Treat it as the checker's opinion.

The model declined two questions: the price of upgrading an email plan, and a dark image on a mobile
site.

### The gate in the live run

The batch check (`runs/gate/threshold.json`) refuses 1 of 200 ExpertWritten questions. The live
pipeline refused 2 of these 30. Both numbers stand; the difference is at the cut-off of 0.73409:

| Question | Batch score | Live score | Batch | Live |
|---|---|---|---|---|
| Site looks wrong on a tablet | 0.7322 | 0.7340 | refused | refused |
| Track the status of a chargeback | 0.7341 | 0.7316 | answered | refused |

The tablet question is the batch check's one refusal, and the live run refused it too, at 0.73400,
0.00009 under the line. The chargeback question passed the batch check by 0.00004 and fell under
the line live. The likely cause: the batch check embeds many questions together and the app
embeds one at a time, and in bf16 those give slightly different vectors. That only matters this
close to the line. It was not tested further. The
chargeback refusal is arguably right: it asks about one customer's case, which the help articles
can't answer.

### Time

| Part | Median | Slowest 5% |
|---|---|---|
| Embed | 100 ms | 188 ms |
| Search | 77 ms | 143 ms |
| Check claims | 1.3 s | 3.7 s |
| Highlight | 0.5 s | 0.9 s |
| Generate | 91 s | 195 s |
| Whole answer | 90 s | 196 s |

The app's own stages take about 2 s. Generation was mostly time spent waiting on the free tier that
day: the log shows many 503 "overloaded" replies and 300-second timeouts before answers came back.

The file ending in `v1` holds seven answers from before the app sent neighbouring sections. Three of
them were declined although a correct article was among the sources, which is why each source now
includes the section before and after its best one.

## Limits

- Answers are measured on 30 questions, because of the free tier.
- The claim checker is a model and was not compared with human labels.
- Generation times reflect the free tier's queue on one day.
- Rewriting follow-ups was tried by hand, not measured.
- The 30 off-topic questions were written for this project, and three got through.
- When the answering model is busy or over quota, the live app answers with `gemini-3.5-flash-lite`.
  The evaluation never does.
- All local times come from one laptop.
