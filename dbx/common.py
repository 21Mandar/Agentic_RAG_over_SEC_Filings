"""Shared Databricks plumbing. Auth comes from DATABRICKS_HOST and
DATABRICKS_TOKEN in .env (a personal access token from Settings > Developer)."""
import functools
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag import config  # noqa: E402  (loads .env)


def require_auth():
    missing = [v for v in ("DATABRICKS_HOST", "DATABRICKS_TOKEN") if not os.getenv(v)]
    if missing:
        sys.exit(f"Set {' and '.join(missing)} in .env. See dbx/README.md.")


@functools.lru_cache(maxsize=1)
def workspace():
    from databricks.sdk import WorkspaceClient
    require_auth()
    return WorkspaceClient()


@functools.lru_cache(maxsize=1)
def search_client():
    from databricks.ai_search.client import AISearchClient
    require_auth()
    return AISearchClient(workspace_url=os.environ["DATABRICKS_HOST"],
                          personal_access_token=os.environ["DATABRICKS_TOKEN"],
                          disable_notice=True)


@functools.lru_cache(maxsize=1)
def warehouse_id():
    """DATABRICKS_WAREHOUSE_ID if set, else the first SQL warehouse (Free
    Edition has one serverless starter warehouse)."""
    if os.getenv("DATABRICKS_WAREHOUSE_ID"):
        return os.environ["DATABRICKS_WAREHOUSE_ID"]
    warehouses = list(workspace().warehouses.list())
    if not warehouses:
        sys.exit("No SQL warehouse found. Create one under SQL > SQL Warehouses.")
    return warehouses[0].id


def sql(statement, wait=600):
    """Run one SQL statement on the warehouse and return its rows."""
    from databricks.sdk.service.sql import StatementState

    w = workspace()
    resp = w.statement_execution.execute_statement(
        statement=statement, warehouse_id=warehouse_id(), wait_timeout="50s")
    deadline = time.time() + wait
    while resp.status.state in (StatementState.PENDING, StatementState.RUNNING):
        if time.time() > deadline:
            raise TimeoutError(statement[:80])
        time.sleep(3)
        resp = w.statement_execution.get_statement(resp.statement_id)
    if resp.status.state != StatementState.SUCCEEDED:
        raise RuntimeError(f"{resp.status.state}: {resp.status.error}\n{statement[:200]}")
    return (resp.result.data_array if resp.result else None) or []
