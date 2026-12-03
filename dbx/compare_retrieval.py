"""Step 3: Pinecone vs Databricks Vector Search on the labeled questions, in MLflow.

    python -m dbx.compare_retrieval                         # baseline, both stores
    python -m dbx.compare_retrieval --strategies baseline,filter --sets specific,comparative

One MLflow run per (store, strategy, question set), with recall@k, MRR and
latency as metrics and the per-question hits as a table, so the runs can be
compared side by side in the Databricks experiment UI.

Only `baseline` is free. Every other strategy calls the chat model to extract
a filter or rewrite queries (Gemini free tier: 500 calls a day), so pick sets
with that in mind: filter+rrf costs two calls per question per store.

The runs log to the Databricks workspace (DBX_EXPERIMENT) when DATABRICKS_HOST
is set, otherwise to a local ./mlruns folder.
"""
import argparse
import os
import statistics
import time

import mlflow

from dbx.common import config
from rag import evaluate, retrieval


def score(strategy, items, k):
    rows, recall, rr, latency = [], [], [], []
    for item in items:
        t0 = time.perf_counter()
        results = retrieval.STRATEGIES[strategy](item["question"], k)
        latency.append(time.perf_counter() - t0)
        sources = [s for s, _ in results]
        gold = evaluate.gold_of(item)
        recall.append(evaluate.recall_at_k(sources, gold, k))
        rr.append(evaluate.reciprocal_rank(sources, gold))
        rows.append({"question": item["question"], "gold": ", ".join(gold),
                     "retrieved": ", ".join(sources), "recall": recall[-1],
                     "rr": rr[-1], "latency_s": round(latency[-1], 3)})
    return rows, {f"recall_at_{k}": statistics.mean(recall),
                  "mrr": statistics.mean(rr),
                  "latency_median_s": statistics.median(latency),
                  "latency_mean_s": statistics.mean(latency)}


def setup_tracking():
    if os.getenv("DATABRICKS_HOST"):
        mlflow.set_tracking_uri("databricks")
        mlflow.set_experiment(config.DBX_EXPERIMENT)
        return f"Databricks experiment {config.DBX_EXPERIMENT}"
    mlflow.set_experiment("sec-rag")
    return "local ./mlruns"


def main(args):
    where = setup_tracking()
    stores = args.stores.split(",")
    summary = []
    for set_name in args.sets.split(","):
        items = evaluate.load_evalset(set_name)
        for strategy in args.strategies.split(","):
            for store in stores:
                config.VECTOR_STORE = store
                name = f"{store}/{strategy}/{set_name}"
                with mlflow.start_run(run_name=name):
                    mlflow.log_params({"vector_store": store, "strategy": strategy,
                                       "question_set": set_name, "k": args.k,
                                       "n_questions": len(items),
                                       "embedding_model": config.EMBED_MODEL,
                                       "chunk_size": config.CHUNK_SIZE,
                                       "chunk_overlap": config.CHUNK_OVERLAP})
                    rows, metrics = score(strategy, items, args.k)
                    mlflow.log_metrics(metrics)
                    mlflow.log_table({k: [r[k] for r in rows] for k in rows[0]},
                                     artifact_file="per_question.json")
                summary.append((name, metrics))
                print(f"{name:40s} recall@{args.k} {metrics[f'recall_at_{args.k}']:.2f}"
                      f"  MRR {metrics['mrr']:.2f}"
                      f"  median {metrics['latency_median_s'] * 1000:.0f} ms")
    print(f"\nlogged {len(summary)} runs to {where}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stores", default="pinecone,databricks")
    p.add_argument("--strategies", default="baseline")
    p.add_argument("--sets", default="specific")
    p.add_argument("--k", type=int, default=config.K)
    main(p.parse_args())
