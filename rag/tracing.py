"""MLflow tracing, stored in Unity Catalog on Databricks. Off unless enabled.

    from rag import tracing
    tracing.enable()            # app.py and the dbx/ scripts call this

What gets traced, and how:

  autolog     mlflow.langchain.autolog() covers the LangGraph nodes, the
              Gemini chat calls (filter extraction, query rewrites, planner,
              answer) and the create_agent tool calls.
  span()      everything autolog cannot see, because it is not LangChain:
              the vector search (Pinecone or Databricks), BM25, the Cohere
              reranker, and the Cloudflare decision model's route and
              diagnose calls.
  run()       the agent's run() is the root span. Its trace is tagged with the
              vector store and policy, and with the chat and decision call
              counts, so traces can be filtered and costed in the UI.

enable() does nothing, and span() is a plain pass-through, when mlflow is not
installed (the Render image does not have it), when DATABRICKS_HOST is unset,
or when MLFLOW_TRACING=off. The app behaves the same either way.
"""
import functools
import os

from . import config

_enabled = False


def enabled():
    return _enabled


def _warehouse_id():
    if os.getenv("MLFLOW_TRACING_SQL_WAREHOUSE_ID"):
        return os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"]
    if os.getenv("DATABRICKS_WAREHOUSE_ID"):
        return os.environ["DATABRICKS_WAREHOUSE_ID"]
    from databricks.sdk import WorkspaceClient
    warehouses = list(WorkspaceClient().warehouses.list())
    if not warehouses:
        raise RuntimeError("UC trace storage needs a SQL warehouse; none found.")
    running = [w for w in warehouses if str(w.state).endswith("RUNNING")]
    return (running or warehouses)[0].id


def enable():
    """Turn tracing on for this process. Returns True if it is on."""
    global _enabled
    if _enabled:
        return True
    if os.getenv("MLFLOW_TRACING", "on").lower() == "off" or not os.getenv("DATABRICKS_HOST"):
        return False
    try:
        import mlflow
        from mlflow.entities.trace_location import UnityCatalog
    except ImportError:
        return False

    mlflow.set_tracking_uri("databricks")
    os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = _warehouse_id()
    mlflow.set_experiment(
        experiment_name=config.DBX_TRACE_EXPERIMENT,
        trace_location=UnityCatalog(catalog_name=config.DBX_CATALOG,
                                    schema_name=config.DBX_SCHEMA))
    mlflow.langchain.autolog()
    _enabled = True
    return True


def span(span_type, name=None):
    """Decorator: a span around a non-LangChain call, only when tracing is on.

    span_type is an mlflow SpanType name as a string ("RETRIEVER", "RERANKER",
    "LLM", ...), so this module imports without mlflow installed."""
    def wrap(fn):
        traced = None

        @functools.wraps(fn)
        def inner(*args, **kwargs):
            nonlocal traced
            if not _enabled:
                return fn(*args, **kwargs)
            if traced is None:
                import mlflow
                from mlflow.entities import SpanType
                traced = mlflow.trace(fn, name=name or fn.__name__,
                                      span_type=getattr(SpanType, span_type))
            return traced(*args, **kwargs)
        return inner
    return wrap


def tag_trace(**tags):
    """Tags on the current trace (string values). No-op when tracing is off."""
    if not _enabled:
        return
    import mlflow
    mlflow.update_current_trace(tags={k: str(v) for k, v in tags.items()})
