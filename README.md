# last-rag

A RAG chat app over a real company's help center that runs on one laptop and shows its work: every
sentence links to its source, every claim is checked, and every stage shows its time, tokens and
cost. Behind it is a measured comparison of common RAG techniques, where the simple setup won.

In 2025 I built an FAQ bot during an internship. I tuned its search by hand, with fixed weights, and
the gains were small. This is that idea again, done properly: each technique is a switch, and a
switch is on by default only if the numbers say it helps.

![A question answered with citations, sources and the stage trace](docs/chat.png)

## What it does

- Answers questions from 6,221 public Wix help articles
  ([WixQA](https://huggingface.co/datasets/Wix/WixQA), MIT license, Wix.com AI Research).
- Refuses when nothing in the articles is close to the question, without calling a model.
- Cites a source for each sentence, checks each cited sentence against that source with a second
  model, and highlights the passage behind it.
- Rewrites follow-ups ("and how do I undo that?") into full questions before searching.
- Remembers finished work on disk, so a repeated question costs nothing.

Search and embedding run on an RTX 3050 laptop GPU with 4 GB of memory. Gemini writes and checks the
answers on its free tier. There are no orchestration frameworks (no LangChain, LangGraph or
LlamaIndex): each stage is a plain Python function.

## Results

### Finding the right article

Share of questions with a correct article in the top five, with 95% intervals, on 200 questions per
set. Times are for ExpertWritten.

| Search | ExpertWritten | Simulated | Median time |
|---|---|---|---|
| Dense (default) | 0.830 [0.78, 0.88] | 0.700 [0.64, 0.76] | 110 ms |
| BM25 | 0.595 [0.53, 0.66] | 0.540 [0.47, 0.61] | 11 ms |
| Hybrid (RRF) | 0.780 [0.72, 0.83] | 0.690 [0.62, 0.76] | 138 ms |
| Dense + MiniLM reranker | 0.780 [0.72, 0.83] | 0.680 [0.61, 0.74] | 384 ms |
| Dense + BGE reranker | 0.840 [0.79, 0.89] | 0.680 [0.61, 0.74] | 896 ms |

Neither keyword search nor a reranker gave a gain that holds up on both sets, so plain dense search
is the default.

### Knowing when not to answer

The gate refuses 27 of 30 off-topic questions and wrongly refuses 1 of 200 real
ones it was not tuned on, scored together in one batch. In the live answer run it refused 2 of 30
real questions; see below.

### Caching (median times)

| Step | First time | Repeated | Questions |
|---|---|---|---|
| Embed the question | 104 ms | 0.04 ms | 400 |
| Search | 59 ms | 0.06 ms | 400 |

### Answer quality, on 30 questions

30 of the 200 ExpertWritten questions, because of the free tier: the 7 an earlier version was asked
(the first 7 in the dataset) plus 23 drawn at random with a fixed seed. Intervals are 95% bootstrap.
Source: `runs/answers/expertwritten/dense__section__html__gemini-4-hydrogen__v2.json`.

| Measure | Result | Count |
|---|---|---|
| Refused by the gate | 6.7% [0, 16.7] | 2 of 30 |
| Declined by the model ("the articles don't cover this") | 7.1% [0, 17.9] | 2 of 28 |
| Answers citing a correct article | 88.5% [73.1, 100] | 23 of 26 |
| Claims the checker found supported (mean per answer) | 97.8% [95.2, 100] | 184 of 187 claims |
| Citations to a source that wasn't given | 0% | 0 of 219 |
| Claims with no citation | 0% | 0 of 187 |
| Word overlap with the expert answer (token F1) | 0.527 [0.471, 0.585] | 26 answers |

The supported-claim rate comes from a Gemini checker that was not compared with human labels, so
treat it as the checker's opinion, not a measured truth.

The 2 gate refusals are explained in [the report](reports/rag_app.md#the-gate-in-the-live-run).

### Where the time goes (30 questions, median / slowest 5%)

| Part | Median | Slowest 5% |
|---|---|---|
| Embed the question | 100 ms | 188 ms |
| Search | 77 ms | 143 ms |
| Check claims | 1.3 s | 3.7 s |
| Highlight the cited text | 0.5 s | 0.9 s |
| Generate the answer (`gemini-4-hydrogen`) | 91 s | 195 s |
| Whole answer | 90 s | 196 s |
| Whole answer, repeated from cache | 0.22 ms | 0.41 ms |

Everything but generation runs in about 2 seconds. The generation time is mostly time spent
waiting on the free tier on the day of the run, which kept answering "overloaded" (503) or timing
out. It says little about the model itself. Cached times leave out replaying the token stream.
Sources: the answer run above and `runs/cache/bench.json`.

## Run it

You need [uv](https://docs.astral.sh/uv/), Node 22, an NVIDIA GPU with about 4 GB of memory, and a
free [Gemini API key](https://aistudio.google.com/apikey).

```bash
uv sync
echo "GEMINI_API_KEY=your-key" > .env

# download the articles and build the search index (needs the GPU, one time)
uv run --no-sync python -c "from lastrag.index import open_table; open_table('html', 'section')"

npm --prefix frontend install
npm --prefix frontend run build
uv run --no-sync python -m lastrag.server   # then open http://127.0.0.1:8000
```

To repeat the measurements:

```bash
uv run --no-sync python -m lastrag.evaluate --chunker section --source html   # retrieval
uv run --no-sync python -m lastrag.gate calibrate                             # the refusal gate
uv run --no-sync python -m lastrag.gate check
uv run --no-sync python -m lastrag.eval_answers --set expertwritten           # answers
uv run --no-sync python -m lastrag.bench_cache                                # cold vs cached
```

## Before you copy these results

This is the smallest honest version of a RAG system. The articles are clean and well structured and
needed little preparation, so the results will not carry over blindly to messy company data. "Off by
default" here means "did not help on this data". The switches are there so you can find out what
helps on yours.

## Next

- Run the answer evaluation on all 200 questions, and on Simulated, when the quota allows.
- A second round on reranking: blending scores, or training a small reranker on this kind of data.
- Sorting questions by type before searching.
- Checking the claim verifier against human labels.
- Query rewriting tricks (HyDE, multi-query) and a retry when the evidence is weak.
- A cache that recognises questions with the same meaning, not just the same words.

## More

- [`reports/rag_app.md`](reports/rag_app.md): how the app was measured, and its limits
- [`reports/retrieval_baselines.md`](reports/retrieval_baselines.md): the retrieval experiments
- [`docs/BUILD_NOTES.md`](docs/BUILD_NOTES.md): what worked and what didn't, step by step
- [`docs/WALKTHROUGH.md`](docs/WALKTHROUGH.md): a plain-language tour of the retrieval code
