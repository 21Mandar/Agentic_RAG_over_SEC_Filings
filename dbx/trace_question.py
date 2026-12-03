"""Run one question through the agent with tracing on, and read the trace back.

    python -m dbx.trace_question "What did Micron say about HBM demand in fiscal 2025?"
    python -m dbx.trace_question --store pinecone "..."

Prints the answer, the spans the trace holds, and a link to the trace in the
Databricks experiment. Costs a few Gemini calls (the agent's usual budget).
"""
import argparse
import os
import time

from dbx.common import config, workspace
from rag import agent, tracing


def main(args):
    config.VECTOR_STORE = args.store
    if not tracing.enable():
        raise SystemExit("Tracing did not turn on. Is DATABRICKS_HOST set and mlflow installed?")
    import mlflow

    state = agent.run(args.question)
    trace_id = mlflow.get_last_active_trace_id()
    print(f"trace id: {trace_id}")
    print(f"\n{state['answer']}\n")
    print(f"{state['scope']} -> {state['strategy']}, verdict {state['verdict']}, "
          f"{state['attempts']} attempt(s), {state['chat_calls']} chat + "
          f"{state['decision_calls']} decision calls, {state['seconds']:.1f} s")

    mlflow.flush_trace_async_logging()
    deadline = time.time() + 60
    trace = None
    while time.time() < deadline:
        try:
            trace = mlflow.get_trace(trace_id)
        except Exception:
            trace = None
        if trace is not None and trace.data.spans:
            break
        time.sleep(5)
    if trace is None or not trace.data.spans:
        raise SystemExit("Trace not readable within 60 s; it may still be exporting.")

    print(f"\n{len(trace.data.spans)} spans:")
    for s in trace.data.spans:
        ms = (s.end_time_ns - s.start_time_ns) / 1e6
        print(f"  {s.span_type or '':10s} {s.name:28s} {ms:7.0f} ms")
    print("tags:", {k: v for k, v in trace.info.tags.items() if not k.startswith("mlflow.")})

    exp = mlflow.get_experiment_by_name(config.DBX_TRACE_EXPERIMENT)
    host = workspace().config.host.rstrip("/")
    print(f"\n{host}/ml/experiments/{exp.experiment_id}/traces/{trace_id.split('/')[-1]}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question")
    p.add_argument("--store", default="databricks", choices=["databricks", "pinecone"])
    main(p.parse_args())
