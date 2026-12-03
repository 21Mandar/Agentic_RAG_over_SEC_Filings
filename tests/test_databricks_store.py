"""Offline: the filter translation, response parsing, dispatch and chunk table."""
import pytest

from rag import chunks, config, databricks_store, retrieval


def test_filter_translation():
    where = {"ticker": {"$eq": "NVDA"}, "fiscal_year": {"$eq": 2025}}
    assert databricks_store.to_databricks_filter(where) == {"ticker": "NVDA", "fiscal_year": 2025}
    assert databricks_store.to_databricks_filter(None) is None
    assert databricks_store.to_databricks_filter({}) is None


def test_filter_rejects_other_operators():
    with pytest.raises(ValueError):
        databricks_store.to_databricks_filter({"fiscal_year": {"$gte": 2024}})


def test_rows_of_drops_score_and_handles_empty():
    resp = {"result": {"data_array": [["NVDA_2026_mdna.txt", "text a", 0.91],
                                      ["MU_2025_business.txt", "text b", 0.80]]}}
    assert databricks_store.rows_of(resp) == [("NVDA_2026_mdna.txt", "text a"),
                                              ("MU_2025_business.txt", "text b")]
    assert databricks_store.rows_of({"result": {"row_count": 0}}) == []


def test_dense_dispatches_to_databricks(monkeypatch):
    calls = {}

    def fake(query, k, where=None):
        calls["args"] = (query, k, where)
        return [("AMD_2024_mdna.txt", "x")]

    monkeypatch.setattr(config, "VECTOR_STORE", "databricks")
    monkeypatch.setattr(databricks_store, "dense", fake)
    out = retrieval.dense("data center revenue", 3, {"ticker": {"$eq": "AMD"}})
    assert out == [("AMD_2024_mdna.txt", "x")]
    assert calls["args"] == ("data center revenue", 3, {"ticker": {"$eq": "AMD"}})


def test_chunk_table_matches_the_pinecone_index():
    rows = chunks.build_chunks()
    assert len(rows) == 2124                      # what notebook 01 indexed
    assert len({r["id"] for r in rows}) == len(rows)
    assert {r["ticker"] for r in rows} == {"NVDA", "AMD", "MU"}
    assert all(isinstance(r["fiscal_year"], int) for r in rows)
    assert all(len(r["text"]) <= config.CHUNK_SIZE for r in rows)


def test_financials_flatten():
    rows = chunks.build_financials()
    assert rows and {r["ticker"] for r in rows} == {"NVDA", "AMD", "MU"}
    assert all(isinstance(r["value"], float) for r in rows)
