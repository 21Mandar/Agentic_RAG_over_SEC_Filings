"""Offline: tracing stays out of the way unless it is switched on.

mlflow is not in requirements.txt (the deployed app does not need it), so these
tests never import it. Where tracing is on, a fake mlflow module stands in.
"""
import sys
import types

import pytest

from rag import tracing


@pytest.fixture
def fake_mlflow(monkeypatch):
    """A stand-in mlflow whose trace() records what it was asked to wrap."""
    seen = {}

    def trace(fn, name, span_type):
        seen.update(name=name, span_type=span_type)
        return fn

    mlflow = types.ModuleType("mlflow")
    mlflow.trace = trace
    entities = types.ModuleType("mlflow.entities")
    entities.SpanType = types.SimpleNamespace(RETRIEVER="RETRIEVER", RERANKER="RERANKER",
                                              LLM="LLM", AGENT="AGENT")
    mlflow.entities = entities
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)
    monkeypatch.setitem(sys.modules, "mlflow.entities", entities)
    return seen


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


def test_span_passes_through_when_off(monkeypatch, fake_mlflow):
    monkeypatch.setattr(tracing, "_enabled", False)

    @tracing.span("RETRIEVER")
    def search(q, k):
        return [("a.txt", q)] * k

    assert search("x", 2) == [("a.txt", "x"), ("a.txt", "x")]
    assert fake_mlflow == {}                             # mlflow never touched
    tracing.tag_trace(vector_store="pinecone")          # no-op, no error


def test_span_wraps_with_mlflow_when_on(monkeypatch, fake_mlflow):
    monkeypatch.setattr(tracing, "_enabled", True)

    @tracing.span("RERANKER", name="cohere_rerank")
    def rerank(q, passages):
        return passages[:1]

    assert rerank("q", [1, 2]) == [1]
    assert fake_mlflow == {"name": "cohere_rerank", "span_type": "RERANKER"}
