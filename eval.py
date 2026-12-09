"""Evaluate Task 9 (LangGraph) against Task 8 (LangChain) on data/gym_test.json.

24 yes/no questions: the 16 from Task 8 ("task8" set) plus 8 harder,
indirectly worded ones ("hard" set). Modes:

  direct          LLM answers true/false from the whole KB, no solver (Task 8 baseline)
  lc-rag          Task 8 LangChain chain: RAG -> formulate -> solve -> self-refine
  lg-base         the same pipeline as a LangGraph graph, all Task 9 additions off
  lg-grade        + LLM relevance judge over the retrieved clauses
  lg-expand       + second retrieval when the kept context is insufficient
  lg-cot          + chain-of-thought formulation
  lg-full         + self-check (lint + LLM judge) with one re-formulation
  lg-full-lint    lg-full, but the self-check uses the lint only (no LLM judge)

Besides accuracy it scores the context given to the LLM against the gold
context: the predicates in the dependency closure of the gold goal.

    python eval.py --mode all
"""

import argparse
import json
import time
from pathlib import Path

from fol_bc.logic import parse_program, parse_query
from logic_lm_lc.chain import DEFAULT_MODEL, build_chain as build_lc_chain
from logic_lm_lc.chain import build_direct_chain, default_llm
from logic_lm_lc.kb import kb_documents
from logic_lm_lg import Options, build_chain as build_lg_chain
from logic_lm_lg.nodes import called_predicates, dependency_closure, doc_clause

ROOT = Path(__file__).resolve().parent
OFF = dict(grade=False, expand=False, cot=False, verify=False)
GRAPH_MODES = {
    "lg-base": OFF,
    "lg-grade": {**OFF, "grade": True},
    "lg-expand": {**OFF, "grade": True, "expand": True},
    "lg-cot": {**OFF, "grade": True, "expand": True, "cot": True},
    "lg-full": {},
    "lg-full-lint": {"verify_llm": False},
}
MODES = ["direct", "lc-rag", *GRAPH_MODES]
KB_CLAUSES = [doc_clause(d) for d in kb_documents()]


def gold_predicates(goal):
    goals, _ = parse_query(goal)
    return {"%s/%d" % k for k in dependency_closure(list(called_predicates(goals)), KB_CLAUSES)}


def context_predicates(context):
    preds = set()
    for line in context.splitlines():
        text = line.split("  %")[0].strip()
        if text and text != "(none)":
            preds.add("%s/%d" % parse_program(text)[0].head.key)
    return preds


def build(mode, llm, k):
    if mode == "direct":
        return build_direct_chain(llm)
    if mode == "lc-rag":
        return build_lc_chain(llm, context_mode="rag", k=k)
    return build_lg_chain(llm, options=Options(k=k, **GRAPH_MODES[mode]))


def run_mode(mode, data, llm, k):
    chain, rows = build(mode, llm, k), []
    for item in data:
        t0 = time.time()
        res = chain.invoke(item["question"])
        row = {"id": item["id"], "set": item["set"], "hops": item["hops"],
               "question": item["question"], "gold_query": item["gold_query"],
               "gold": item["answer"]}
        if mode == "direct":
            pred = res
        else:
            pred = res.answer
            need, have = gold_predicates(item["gold_query"]), context_predicates(res.context)
            row.update(goal=res.goal, rounds=res.rounds, errors=res.errors, trace=res.trace,
                       context=res.context,
                       ctx_recall=len(need & have) / len(need),
                       ctx_precision=len(need & have) / len(have) if have else 0.0,
                       ctx_size=len([l for l in res.context.splitlines() if l.strip()]))
            if mode != "lc-rag":
                row.update(llm_calls=res.llm_calls, steps=res.steps, reasoning=res.reasoning,
                           retrieval_rounds=res.retrieval_rounds,
                           verify_feedback=res.verify_feedback, grades=res.grades)
        row.update(predicted=pred, correct=pred is item["answer"], executed=pred is not None,
                   seconds=round(time.time() - t0, 2))
        rows.append(row)
        print(f"  {item['id']:7} {item['set']:5} gold={str(item['answer']):5} pred={str(pred):5} "
              f"{'ok ' if row['correct'] else 'BAD'} {row.get('goal', '')}", flush=True)
    return rows


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def summarize(rows):
    s = {"n": len(rows), "accuracy": mean(r["correct"] for r in rows),
         "acc_task8": mean(r["correct"] for r in rows if r["set"] == "task8"),
         "acc_hard": mean(r["correct"] for r in rows if r["set"] == "hard"),
         "exe_rate": mean(r["executed"] for r in rows),
         "seconds": mean(r["seconds"] for r in rows)}
    if "goal" in rows[0]:
        s.update(goal_exact=mean(r["goal"].replace(" ", "") == r["gold_query"].replace(" ", "")
                                 for r in rows),
                 refined=sum(r["rounds"] > 0 for r in rows),
                 ctx_recall=mean(r["ctx_recall"] for r in rows),
                 ctx_precision=mean(r["ctx_precision"] for r in rows),
                 ctx_size=mean(r["ctx_size"] for r in rows))
    if "llm_calls" in rows[0]:
        s.update(llm_calls=mean(r["llm_calls"] for r in rows),
                 expanded=sum(r["retrieval_rounds"] > 0 for r in rows),
                 verify_rejects=sum(bool(r["verify_feedback"]) for r in rows))
    return s


def fmt(v, pct=True):
    if v is None:
        return "-"
    return f"{v:.0%}" if pct else f"{v:.1f}"


def print_table(table):
    cols = [("accuracy", 1), ("acc_task8", 1), ("acc_hard", 1), ("goal_exact", 1),
            ("ctx_recall", 1), ("ctx_precision", 1), ("ctx_size", 0), ("llm_calls", 0),
            ("seconds", 0)]
    print(f"\n{'mode':13}" + "".join(f"{c:>14}" for c, _ in cols))
    for mode, s in table.items():
        print(f"{mode:13}" + "".join(f"{fmt(s.get(c), p):>14}" for c, p in cols))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="all", choices=MODES + ["all"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    data = json.loads((ROOT / "data" / "gym_test.json").read_text())[: a.limit]
    llm = default_llm(a.model)
    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    tag = a.model.replace(":", "_")
    summary_path = out_dir / f"summary_{tag}.json"
    table = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for mode in MODES if a.mode == "all" else [a.mode]:
        print(f"== {mode} ({a.model})", flush=True)
        rows = run_mode(mode, data, llm, a.k)
        table[mode] = summarize(rows)
        (out_dir / f"{mode}_{tag}.json").write_text(
            json.dumps({"summary": table[mode], "rows": rows}, indent=2))
        summary_path.write_text(json.dumps(table, indent=2))
    print_table({m: table[m] for m in MODES if m in table})


if __name__ == "__main__":
    main()
