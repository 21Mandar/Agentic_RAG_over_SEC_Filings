"""Step 2: a Vector Search endpoint and a Delta Sync index over the chunk table.

    python -m dbx.build_index

The embeddings are self-managed (the table's `embedding` column), not computed
by Databricks, so queries embed with the same qwen3 model the Pinecone index
used. TRIGGERED sync: the index updates when you call sync(), which is what a
corpus that changes once a year needs, and it costs nothing in between.

Free Edition allows one endpoint. Creating it takes a few minutes the first time.
"""
import argparse

from dbx.common import config, search_client

DIM = 1024        # qwen3-embedding-0.6b


def ensure_endpoint(vsc):
    names = [e["name"] for e in vsc.list_endpoints().get("endpoints", [])]
    if config.DBX_VS_ENDPOINT in names:
        print(f"endpoint {config.DBX_VS_ENDPOINT} exists")
        vsc.wait_for_endpoint(config.DBX_VS_ENDPOINT, verbose=True)
        return
    print(f"creating endpoint {config.DBX_VS_ENDPOINT} (a few minutes)")
    vsc.create_endpoint_and_wait(config.DBX_VS_ENDPOINT, endpoint_type="STANDARD", verbose=True)


def main(args):
    vsc = search_client()
    ensure_endpoint(vsc)
    try:
        index = vsc.get_index(config.DBX_VS_ENDPOINT, config.DBX_INDEX)
        print(f"index {config.DBX_INDEX} exists; syncing")
        index.sync()
    except Exception:
        print(f"creating index {config.DBX_INDEX}")
        index = vsc.create_delta_sync_index(
            endpoint_name=config.DBX_VS_ENDPOINT,
            index_name=config.DBX_INDEX,
            source_table_name=config.DBX_CHUNKS_TABLE,
            primary_key="id",
            pipeline_type="TRIGGERED",
            embedding_dimension=DIM,
            embedding_vector_column="embedding",
            columns_to_sync=["id", "source", "ticker", "fiscal_year", "section", "text"])
    index.wait_until_ready(verbose=True, wait_for_updates=True)
    print(index.describe().get("status"))


if __name__ == "__main__":
    main(argparse.ArgumentParser(description=__doc__).parse_args())
