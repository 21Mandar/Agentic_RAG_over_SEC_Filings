"""Dense search against the Databricks Vector Search index.

Same contract as the Pinecone path in retrieval.dense():

    search(query, k, where) -> [(source_file, passage_text), ...]   best first

`where` arrives in Pinecone's operator form, {"ticker": {"$eq": "NVDA"}}, so
the strategies above do not change. Databricks wants plain equality,
{"ticker": "NVDA"}, and the translation lives here.
"""
import functools
import os

from . import config

COLUMNS = ["source", "text"]


def to_databricks_filter(where):
    """{"ticker": {"$eq": "NVDA"}, "fiscal_year": {"$eq": 2025}}
    -> {"ticker": "NVDA", "fiscal_year": 2025}. None stays None."""
    if not where:
        return None
    out = {}
    for field, cond in where.items():
        if isinstance(cond, dict):
            if set(cond) != {"$eq"}:
                raise ValueError(f"only $eq filters are translated, got {cond}")
            out[field] = cond["$eq"]
        else:
            out[field] = cond
    return out


@functools.lru_cache(maxsize=1)
def index():
    from databricks.ai_search.client import AISearchClient

    for var in ("DATABRICKS_HOST", "DATABRICKS_TOKEN"):
        if not os.getenv(var):
            raise RuntimeError(f"VECTOR_STORE=databricks needs {var} in .env")
    client = AISearchClient(workspace_url=os.environ["DATABRICKS_HOST"],
                            personal_access_token=os.environ["DATABRICKS_TOKEN"],
                            disable_notice=True)
    return client.get_index(config.DBX_VS_ENDPOINT, config.DBX_INDEX)


@functools.lru_cache(maxsize=1)
def _embeddings():
    return config.embeddings()


def rows_of(response):
    """The response is {"result": {"data_array": [[source, text, score], ...]}}."""
    data = (response.get("result") or {}).get("data_array") or []
    return [(row[0], row[1]) for row in data]


def dense(query, k, where=None):
    vector = _embeddings().embed_query(query)
    response = index().similarity_search(
        columns=COLUMNS, query_vector=vector,
        filters=to_databricks_filter(where), num_results=k)
    return rows_of(response)
