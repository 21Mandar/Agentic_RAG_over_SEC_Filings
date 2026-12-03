"""Offline: tracing stays out of the way unless it is switched on."""
import mlflow

from rag import tracing


def test_enable_is_a_noop_without_databricks(monkeypatch):
    monkeypatch.delenv("DATABRICKS_HOST", raising=False)
    monkeypatch.setattr(tracing, "_enabled", False)
    assert tracing.enable() is False
    assert not tracing.enabled()


def test_enable_respects_the_off_switch(monkeypatch):
    monkeypatch.setenv("DATABRICKS_HOST", "https://example.cloud.databricks.com")
    monkeypatch.setenv("MLFLOW_TRACING", "off")
    monkeypatch.setattr(tracing, "_enabled", False)
    assert tracing.enable() is False


def test_span_passes_through_when_off(monkeypatch):
    monkeypatch.setattr(tracing, "_enabled", False)
    monkeypatch.setattr(mlflow, "trace", lambda *a, **k: (_ for _ in ()).throw(AssertionError))

    @tracing.span("RETRIEVER")
    def search(q, k):
        return [("a.txt", q)] * k

    assert search("x", 2) == [("a.txt", "x"), ("a.txt", "x")]
    tracing.tag_trace(vector_store="pinecone")          # no-op, no error


def test_span_wraps_with_mlflow_when_on(monkeypatch):
    seen = {}

    def fake_trace(fn, name, span_type):
        seen.update(name=name, span_type=span_type)
        return fn

    monkeypatch.setattr(tracing, "_enabled", True)
    monkeypatch.setattr(mlflow, "trace", fake_trace)

    @tracing.span("RERANKER", name="cohere_rerank")
    def rerank(q, passages):
        return passages[:1]

    assert rerank("q", [1, 2]) == [1]
    assert seen == {"name": "cohere_rerank", "span_type": "RERANKER"}
