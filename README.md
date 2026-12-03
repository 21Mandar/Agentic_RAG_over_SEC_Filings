# DADA2 — Agentic RAG over SEC Filings

An agentic retrieval-augmented generation (RAG) system that answers questions about the annual 10-K filings of **NVIDIA, AMD and Micron**. A small decision model routes each question and checks whether the retrieved passages actually answer it. When they don't, the agent retries with a stronger search or breaks the question into sub-questions. Answers cite the filing sections they came from.

The same agent runs on two stacks. By default it searches Pinecone. It can also use **Databricks**: Delta tables in Unity Catalog, a Vector Search index and MLflow tracing (see [Running on Databricks](#running-on-databricks)).

```
Deployed app: https://sec-filings-agent-pmtr.onrender.com
```

> The free Render tier sleeps when idle, so the first request can take about a minute.

## Why this is hard

The corpus holds three chip companies that write about the same topics (export controls, HBM supply, TSMC, AI demand) in similar words, year after year. A question about NVIDIA's fiscal 2026 risk factors has 26 other files full of near misses, so plain similarity search often returns the wrong company or year. The project measures which retrieval strategies fix that, and which agent design makes the best use of them.

## How it works

```
route (decision model) ─┬─> lookup (figure questions → XBRL financials) ─> answer
                        └─> retrieve ─> diagnose (decision model) ─> decide
                                                                      ├─ sufficient / absent ─> answer (chat model)
                                                                      ├─ wrong_words ────────> stronger search ─> retrieve
                                                                      └─ incomplete ─────────> plan ─> execute ─> diagnose
```

- **Chat model** (`gemini-3.5-flash-lite`) writes queries, plans and answers.
- **Decision model** (`clef-flash` on Cloudflare Workers AI) does the classification. It returns a probability for every option instead of prose, so the graph can fall back to a default when it is unsure. It decides two things: which kind of question this is, and whether the passages found are enough.
- **LangGraph** wires the nodes together, with at most 3 retrieval attempts per question.
- **A `Policy`** sets how far the agent trusts the decision model's verdicts (see [Verdict policy](#verdict-policy)).
- **Two tools** are exposed to the agent:
  - `search_filings` runs the diagnosing retrieval graph.
  - `financial_fact` reads exact figures from the XBRL financials files.
- **Vector store** is set by `VECTOR_STORE`: `pinecone` (default) or `databricks`. Every strategy goes through one `dense()` function, so switching stores changes nothing else in the agent.

### Retrieval strategies

Each strategy adds one idea to the one before it, so the comparison stays fair. They all share the signature `search(question, k) -> [(source_file, passage_text), ...]`.

| Strategy | Adds |
|---|---|
| `baseline` | Dense vector search (Pinecone or Databricks Vector Search) |
| `with_filter` | A metadata filter (company, year, section) extracted from the question |
| `filter_rrf` | Multi-query: 4 LLM rewrites fused with Reciprocal Rank Fusion (constant 60) |
| `filter_rrf_rerank` | Cohere `rerank-v3.5` reorders a pool of 10 down to 5 |
| `hybrid_rrf` | BM25 keyword search fused with dense search |

### The `ladder` agent (baseline for comparison)

`rag/ladder.py` is a simpler agent without a decision model. The chat model grades its own results, and each failed grade moves up one rung: `filter` → `filter+rrf` → `filter+rrf+rerank`. The write-up below compares it against the diagnosis agent.

## Corpus

- **27 section files:** Item 1 (Business), Item 1A (Risk Factors) and Item 7 (MD&A) from 9 10-K filings: NVIDIA, AMD and Micron, 3 fiscal years each.
- **3 XBRL financials files:** structured figures from EDGAR.
- **`corpus/manifest.csv`:** company, year, section and SEC source URL for every file.
- **Index:** chunks of 1200 characters with 150 overlap, embedded with `qwen3-embedding-0.6b` (1024 dimensions) in Pinecone index `dada2-1024`. The same 2,124 chunks and vectors are also in the Delta table `workspace.sec_rag.chunks` and its Vector Search index.

## Evaluation

`eval/` holds 34 labeled questions in three sets:

| Set | Questions | What it tests |
|---|---|---|
| `evalset.json` (specific) | 14 | One company and year, one gold file, a reference answer from the filing |
| `evalset_hard.json` (comparative) | 10 | Several companies or years, several gold files |
| `evalset_absent.json` (not covered) | 10 | Things the filings do not contain (other companies' figures, executive pay, off-topic). Competitor names appear in the corpus, their figures do not. The right answer is to say so. |

Retrieval is scored with recall@k and MRR. Answers are scored three ways: an LLM judge that sees the reference answer when there is one (and grades the "not covered" set on whether the agent declines instead of inventing), **citation recall** (the share of gold files the answer cites, which needs no judge), and cost per question (chat calls, decision calls, seconds).

### Results

The first comparison, before the verdict policy below existed: 14 questions (`specific[:8] + comparative[:6]`), one run each, with `gemini-3.5-flash-lite` as chat model and judge.

| Agent | Accuracy | Chat calls/q | Decision calls/q | s/q |
|---|---|---|---|---|
| `ladder` | 0.93 | 4.9 | 0 | 18.5 |
| diagnosis agent | 0.64 | 2.9 | 2.4 | 11.0 |

The two routers (decision model vs. chat model) labeled 20 and 19 of 24 questions correctly. The decision model was about twice as fast (0.43 s vs 0.89 s per call), and its calls do not count against the Gemini quota.

That is a small sample with one run per agent, and the judge saw neither the passages nor the reference answers. `benchmark.py` replaces it with repeated runs on all 34 questions and reference-aware judging (see [Benchmark](#benchmark)).

### What the first comparison found

The diagnosis agent was four questions behind the ladder, and none of its failures came from routing. Two came from how it trusted the decision model:

- **An unsure `absent` ended the run.** For "What target markets does NVIDIA include in its business for fiscal year 2024?", a passage from the gold file `NVDA_2024_business.txt` was retrieved, but on the third attempt the decision model returned `absent` at only 0.50. `diagnose` only overrode an unsure `absent` while attempts remained, so at the cap it stood, and `answer` returned a fixed "the filings do not cover that" without a chat call. The ladder, run on the same question, found only a passage saying the markets remain competitive, cited it, and said the passages did not list them. Both failed to name the markets, but the ladder showed what it had found and the diagnosis agent discarded it.
- **An unsure `sufficient` was never checked.** On NVIDIA's export controls over three years, the verdict was `sufficient` at 0.45 and the agent answered after one search.

A third miss was the judge's, not the agent's: the $4.5 billion H20 answer matches the reference, but the judge saw neither the passages nor the reference and rejected fiscal 2026 as hypothetical. Re-running the same agent moved the score by two questions, so a single run is not enough to separate the agents.

### Verdict policy

Both findings became an explicit, switchable `Policy` in `rag/agent.py`:

| | `LEGACY` (original) | `DEFAULT_POLICY` |
|---|---|---|
| `absent` | Ends the run once past 0.8 probability, or when attempts run out, with a canned reply and no chat call | Escalated like a search miss while attempts remain. If attempts run out, the chat model still reads the passages and says what they do and do not contain |
| `sufficient` | Accepted at any probability | Below 0.7 it is not accepted while attempts remain: search harder, or plan if already on the strongest search |

The cost of the fix is one or more extra searches on questions the filings do not cover, which is why the "not covered" set exists: it is where the fixed agent should pay, and where the legacy agent's shortcut should look best.

Unit tests pin both behaviours, including a regression test that replays the failure above through the whole graph with a scripted decision model.

A related fix: the figures `lookup` could only name NVDA, AMD or MU, so a question about another company's revenue was answered with one of the three companies' numbers. It now has an explicit `OTHER` option and reports that no figures exist.

### Benchmark

```bash
python benchmark.py run --repeats 3 --budget 400   # resumable; --budget caps chat calls per invocation
python benchmark.py report                          # writes results/SUMMARY.md
```

It runs `ladder`, `diagnosis-legacy` and `diagnosis-fixed` over all 34 questions. Each result is appended to `results/runs.jsonl` as it finishes and finished runs are skipped on the next call, so a full run can be split across days under the Gemini free tier (500 requests a day). The report gives accuracy as mean and standard deviation across repeats, citation recall, cost per question, and how many questions improved or got worse between the legacy and fixed policies.

### Limitations

- The judge is the same model family as the agent's chat model. Reading a sample of its verdicts in `results/runs.jsonl` is part of trusting a number.
- The comparative questions have gold files but no reference answers, so they are judged on the question alone, plus citation recall.
- The corpus is nine 10-K filings (three companies, three years). Results on this corpus say little about other document types.
- The thresholds (`sufficient_min = 0.7`, `ABSENT_SURE = 0.8`) were set by judgment and not tuned. `Policy` takes them as parameters so they can be swept.

## Running on Databricks

The retrieval layer was moved to Databricks Free Edition to compare the same agent on a second stack. The chunks and the embedding model are the same as in Pinecone, so any difference in the numbers comes from the vector store alone.

- **Delta Lake + Unity Catalog:** `chunks` (2,124 rows: text, company, year, section and the qwen3 embedding, with Change Data Feed on) and `financials` (the XBRL figures, one row per company, concept and period).
- **Vector Search:** a Delta Sync index over `chunks`. Databricks reads the vectors from the table's `embedding` column instead of computing its own, so queries use the same qwen3 model as Pinecone. The sync is triggered manually, which is enough for a corpus that changes once a year.
- **MLflow experiments:** `dbx/compare_retrieval.py` logs one run per store, strategy and question set, with recall@k, MRR, latency and a per-question table.
- **MLflow tracing:** stored in Unity Catalog tables. LangChain autologging covers the graph nodes and the Gemini calls, and manual spans cover what autologging can't see: vector search, BM25, the Cohere reranker and the decision model. Each trace is tagged with the vector store, policy, verdict and call counts. Tracing turns on only when `DATABRICKS_HOST` is set and mlflow is installed, so the Render app is unchanged.

### Pinecone vs Databricks

Baseline strategy (no filter, query rewrites or reranker, and so no chat-model calls), k = 5, one run each:

| Question set | Store | Recall@5 | MRR | Median latency |
|---|---|---|---|---|
| specific (14) | Pinecone | 0.71 | 0.43 | 685 ms |
| specific (14) | Databricks | 0.71 | 0.43 | 696 ms |
| comparative (10) | Pinecone | 0.48 | 0.40 | 621 ms |
| comparative (10) | Databricks | 0.48 | 0.38 | 709 ms |

Both stores return the same files. The one MRR difference is a near-tie in the comparative set ranked in the other order. Most of the latency is the Cloudflare call that embeds each query, which both stores make, so these numbers don't separate the two stores' speed.

A traced run of one question on Databricks shows where the time goes. The first Gemini call, which extracts the filter, took about 8.5 s of a 25 s run, while each vector search took 0.5–0.7 s.

### Run it

```bash
pip install -r requirements-databricks.txt
# add DATABRICKS_HOST and DATABRICKS_TOKEN to .env
python -m dbx.load_delta          # chunk, embed, load the Delta tables
python -m dbx.build_index         # Vector Search endpoint and index
python -m dbx.compare_retrieval   # Pinecone vs Databricks, logged to MLflow
python -m dbx.trace_question "What did Micron say about HBM demand in fiscal 2025?"
```

Set `VECTOR_STORE=databricks` to run the app or the benchmark on Databricks. [`dbx/README.md`](dbx/README.md) covers setup and the Free Edition limits.

## Repository layout

```
app.py              Gradio web app (Render entry point)
agentui.py          Chat UI that streams each agent step
benchmark.py        Repeated, resumable benchmark and report
rag/
  config.py         Settings: models, chunking, K, thresholds
  retrieval.py      The retrieval strategies
  agent.py          Router, diagnosis, Policy, planner and the LangGraph graph
  decide.py         Decision-model client (Cloudflare Workers AI)
  ladder.py         Baseline ladder agent
  embed.py          Cloudflare embeddings client
  evaluate.py       Metrics, judges, citation recall and cost accounting
  util.py           Rate-limit-aware retry helper
  chunks.py         Chunk and financials tables, built as the index was
  databricks_store.py  Dense search against Databricks Vector Search
  tracing.py        MLflow tracing (no-op unless DATABRICKS_HOST is set)
dbx/                Databricks scripts: Delta load, index, comparison, tracing
requirements-databricks.txt  Extra packages for the Databricks path
DADA2_0*.ipynb      The build-up in order: corpus and index (01), retrieval
                    strategies (02), the agent (03) and the evaluation (04)
figures/            Architecture and graph diagrams used by the notebooks
tests/              Offline test suite (faked decision model, retrieval and chat)
corpus/             Filing sections, financials and manifest
eval/               Labeled question sets
.github/workflows/  CI: runs the tests
render.yaml         Render Blueprint
```

## Getting started

### Prerequisites

- Python 3.13 (matches `render.yaml`)
- A Pinecone index already built from the corpus. The deployed app only searches the index and never builds it, and notebook `DADA2_01_Corpus_and_Index.ipynb` is what builds it.
- API keys:

| Variable | Used for |
|---|---|
| `GOOGLE_API_KEY` | Gemini chat model (free tier: 15 requests/min, 500/day) |
| `PINECONE_API_KEY` | Vector index |
| `CLOUDFLARE_API_TOKEN` | Decision model and embeddings (Workers AI permission) |
| `CLOUDFLARE_ACCOUNT_ID` | Cloudflare account |
| `COHERE_API_KEY` | `rerank-v3.5` reranker |
| `DATABRICKS_HOST`, `DATABRICKS_TOKEN` | Optional: Databricks workspace URL and personal access token, for `VECTOR_STORE=databricks`, the `dbx/` scripts and tracing |

### Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# create .env with the variables listed above
python app.py              # http://localhost:7860
```

Set `EMBEDDINGS=cloudflare` (the default) so the app embeds questions the same way the index was built. `.env` is git-ignored. Never commit API keys.

### Run the tests

```bash
pip install pytest
python -m pytest -q
```

The suite is offline: the decision model, retrieval and chat model are faked, so it needs no API keys. It covers the verdict policy, routing, the graph end to end with a scripted decision model, the retrieval metrics, the judges, the benchmark's aggregation, the Databricks filter translation and chunk table, and the tracing switch. It does not need the Databricks packages or mlflow. CI runs it on every push and pull request.

### Deploy to Render

`render.yaml` is a Render Blueprint. In Render choose **New + → Blueprint**, pick this repo, and enter the five secret variables when prompted. Render runs `pip install -r requirements.txt` and then `python app.py`.

## Tech stack

Python · LangChain · LangGraph · Gemini · Cloudflare Workers AI · Pinecone · Databricks (Delta Lake, Unity Catalog, Vector Search) · MLflow · Cohere · BM25 · Gradio · Render
