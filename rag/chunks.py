"""The chunk table, built the same way notebook 01 built the Pinecone index.

Same splitter, same sizes, same four metadata fields. The only addition is a
stable id per chunk (file::position), which a Delta Sync index needs as its
primary key and which makes a re-run overwrite rows instead of duplicating them.
"""
import csv
import json
import os

from . import config


def manifest():
    with open(config.MANIFEST) as f:
        return {row["file"]: row for row in csv.DictReader(f)}


def build_chunks():
    """[{id, source, ticker, fiscal_year, section, text}, ...] in file order."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
    rows = []
    for name, meta in sorted(manifest().items()):
        with open(os.path.join(config.SECTIONS, name), encoding="utf-8") as f:
            text = f.read()
        for i, piece in enumerate(splitter.split_text(text)):
            rows.append({"id": f"{name}::{i:04d}", "source": name,
                         "ticker": meta["ticker"],
                         "fiscal_year": int(meta["fiscal_year"]),
                         "section": meta["section"], "text": piece})
    return rows


def build_financials():
    """The XBRL files flattened to one row per (ticker, concept, period)."""
    rows = []
    for ticker in config.TICKERS:
        path = os.path.join(config.FINANCIALS, f"{ticker}_financials.json")
        with open(path) as f:
            data = json.load(f)
        for concept, series in data["facts"].items():
            for period_end, value in series.items():
                rows.append({"ticker": ticker, "concept": concept,
                             "period_end": period_end, "value": float(value)})
    return rows
