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
ones it was not tuned on.

### Caching (median times)

| Step | First time | Repeated | Questions |
|---|---|---|---|
| Embed the question | 108 ms | 0.04 ms | 400 |
| Search | 60 ms | 0.06 ms | 400 |

### Answer quality: in progress, on 60 questions

The answer evaluation is capped at 60 of the 200 ExpertWritten questions, because the free tier allows
only 20 calls a day to the answering model. It is not finished, so there are no numbers here yet.

## Run it

You need [uv](https://docs.astral.sh/uv/), Node 22, an NVIDIA GPU with about 4 GB of memory, and a
free [Gemini API key](https://aistudio.google.com/apikey).

```bash
uv sync
echo "GEMINI_API_KEY=your-key" > .env   # more keys: GEMINI_API_KEY_1, _2, ... are rotated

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

- Finish the 60-question answer evaluation, and run all 200 when the quota allows.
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
