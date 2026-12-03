# The same agent on Databricks

The SEC filings agent normally searches a Pinecone index. This folder rebuilds
that index on Databricks and compares the two stores on the labeled questions.

- **Delta tables in Unity Catalog**: `chunks` (2,124 rows with text, metadata
  and the qwen3 embedding) and `financials` (the XBRL figures, one row per
  ticker, concept and period).
- **Vector Search**: a Delta Sync index over `chunks`. The embeddings are
  self-managed, so both stores hold identical vectors and differ only in the
  store.
- **MLflow**: one run per store, strategy and question set, with recall@k, MRR,
  latency and the per-question hits.

The agent code doesn't change. `retrieval.dense()` reads `VECTOR_STORE` and
sends the query to Pinecone or Databricks. Every strategy and both agents sit
on top of that function.

## Setup (Databricks Free Edition)

1. Sign up at https://www.databricks.com/learn/free-edition.
2. Copy the workspace URL from the browser address bar, for example
   `https://dbc-xxxx.cloud.databricks.com`.
3. Go to **Settings > Developer > Access tokens > Generate new token**.
4. Add both values to `.env`:

   ```
   DATABRICKS_HOST=https://dbc-xxxx.cloud.databricks.com
   DATABRICKS_TOKEN=dapi...
   ```

5. Install the extra packages:

   ```
   pip install -r requirements-databricks.txt
   ```

## Run

```
python -m dbx.load_delta          # chunk, embed (about 4 min), load the Delta tables
python -m dbx.build_index         # endpoint + Delta Sync index (first time: several minutes)
python -m dbx.compare_retrieval   # Pinecone vs Databricks, logged to MLflow
```

To run the app or the benchmark on Databricks, set `VECTOR_STORE=databricks`.

## Free Edition limits that matter here

- One Vector Search endpoint, limited to one unit. That's enough for 2,124 chunks.
- Idle compute shuts down, so the first query after a pause is slow. Latency
  numbers come from the median over warm queries.
- Free Edition is for non-commercial use.
