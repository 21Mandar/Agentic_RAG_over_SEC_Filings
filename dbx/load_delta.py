"""Step 1: the corpus into Unity Catalog as Delta tables.

    python -m dbx.load_delta

  1. Chunk the 27 section files exactly as the Pinecone index was chunked.
  2. Embed every chunk with the same qwen3-embedding-0.6b (Cloudflare), so the
     two vector stores hold identical vectors.
  3. Write Parquet, upload it to a UC volume, and CREATE TABLE ... AS SELECT
     from it on the SQL warehouse. Change Data Feed is on, because a Delta
     Sync index reads the table's changes.
  4. The same for the XBRL financials, one row per (ticker, concept, period).

Re-running replaces both tables.
"""
import argparse
import io
import os
import time

import pyarrow as pa
import pyarrow.parquet as pq

from dbx.common import config, sql, workspace
from rag.chunks import build_chunks, build_financials

VOLUME_DIR = f"/Volumes/{config.DBX_CATALOG}/{config.DBX_SCHEMA}/{config.DBX_VOLUME}"


def embed(rows, batch=100):
    emb = config.embeddings()
    vectors = []
    for start in range(0, len(rows), batch):
        vectors.extend(emb.embed_documents([r["text"] for r in rows[start:start + batch]]))
        print(f"  embedded {min(start + batch, len(rows))}/{len(rows)}", end="\r")
    print()
    return vectors


def upload(table: pa.Table, name):
    buf = io.BytesIO()
    pq.write_table(table, buf)
    buf.seek(0)
    path = f"{VOLUME_DIR}/{name}"
    workspace().files.upload(path, buf, overwrite=True)
    return path


def main(args):
    print(f"schema and volume in {config.DBX_CATALOG}")
    sql(f"CREATE SCHEMA IF NOT EXISTS {config.DBX_CATALOG}.{config.DBX_SCHEMA}")
    sql(f"CREATE VOLUME IF NOT EXISTS {config.DBX_CATALOG}.{config.DBX_SCHEMA}.{config.DBX_VOLUME}")

    rows = build_chunks()
    print(f"{len(rows)} chunks; embedding with {config.EMBED_MODEL}")
    t0 = time.time()
    vectors = embed(rows)
    print(f"  {time.time() - t0:.0f} s, {len(vectors[0])} dimensions")

    chunks = pa.table({
        **{k: [r[k] for r in rows] for k in ("id", "source", "ticker", "section", "text")},
        "fiscal_year": pa.array([r["fiscal_year"] for r in rows], pa.int32()),
        "embedding": pa.array(vectors, pa.list_(pa.float32())),
    })
    path = upload(chunks, "chunks.parquet")
    sql(f"""CREATE OR REPLACE TABLE {config.DBX_CHUNKS_TABLE}
            (id STRING NOT NULL, source STRING, ticker STRING, section STRING,
             text STRING, fiscal_year INT, embedding ARRAY<FLOAT>)
            TBLPROPERTIES (delta.enableChangeDataFeed = true)""")
    sql(f"""INSERT INTO {config.DBX_CHUNKS_TABLE}
            SELECT id, source, ticker, section, text, fiscal_year, embedding
            FROM read_files('{path}', format => 'parquet')""")

    fin = build_financials()
    path = upload(pa.Table.from_pylist(fin), "financials.parquet")
    sql(f"""CREATE OR REPLACE TABLE {config.DBX_FINANCIALS_TABLE} AS
            SELECT ticker, concept, CAST(period_end AS DATE) AS period_end, value
            FROM read_files('{path}', format => 'parquet')""")

    n_chunks = sql(f"SELECT COUNT(*) FROM {config.DBX_CHUNKS_TABLE}")[0][0]
    n_fin = sql(f"SELECT COUNT(*) FROM {config.DBX_FINANCIALS_TABLE}")[0][0]
    print(f"{config.DBX_CHUNKS_TABLE}: {n_chunks} rows")
    print(f"{config.DBX_FINANCIALS_TABLE}: {n_fin} rows")


if __name__ == "__main__":
    main(argparse.ArgumentParser(description=__doc__).parse_args())
