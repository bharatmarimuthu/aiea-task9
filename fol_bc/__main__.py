"""Command line:
    python -m fol_bc KB_FILE "QUERY" [--proof] [--trace] [--limit N]
    python -m fol_bc KB_FILE --nl "natural-language yes/no question" [--engine graph|chain]
        graph: Task 9 LangGraph Logic-LM (default); chain: Task 8 LangChain Logic-LM"""

import argparse

from .engine import KB, DepthLimitExceeded
from .goal_tree import goal_tree, pretty


def main():
    ap = argparse.ArgumentParser(prog="python -m fol_bc", description=__doc__)
    ap.add_argument("kb", help="knowledge base file (Prolog-style clauses)")
    ap.add_argument("query", nargs="?", help='e.g. "grandparent(X, bart)"')
    ap.add_argument("--nl", metavar="QUESTION",
                    help="ask in English: a LangChain Logic-LM chain (RAG + LLM) writes the "
                         "goal, this engine proves it")
    ap.add_argument("--model", default="llama3.2", help="Ollama chat model for --nl")
    ap.add_argument("--engine", default="graph", choices=["graph", "chain"],
                    help="--nl pipeline: Task 9 LangGraph graph or Task 8 LangChain chain")
    ap.add_argument("--show-steps", action="store_true", help="--nl graph: print every node run")
    ap.add_argument("--context", default="rag", choices=["rag", "full", "none"],
                    help="KB context given to the LLM for --nl")
    ap.add_argument("--proof", action="store_true", help="print a proof tree for each answer")
    ap.add_argument("--trace", action="store_true", help="print CALL/EXIT/FAIL for every goal")
    ap.add_argument("--tree", action="store_true", help="print the AND/OR goal tree instead")
    ap.add_argument("--limit", type=int, help="stop after N answers")
    ap.add_argument("--max-depth", type=int, default=500)
    args = ap.parse_args()

    if args.nl:
        # imported lazily: LangChain / LangGraph are optional for the plain engine
        if args.engine == "chain":
            from logic_lm_lc.__main__ import run
            run(args.nl, kb=args.kb, model=args.model, context=args.context)
        else:
            from logic_lm_lc.chain import default_llm
            from logic_lm_lg import build_chain
            result = build_chain(default_llm(args.model), kb_path=args.kb).invoke(args.nl)
            print(result.render(show_steps=args.show_steps))
        return
    if not args.query:
        ap.error("give a QUERY or --nl QUESTION")

    kb = KB.from_file(args.kb, max_depth=args.max_depth, trace=args.trace)
    if args.tree:
        print(pretty(goal_tree(kb, args.query)))
        return
    n = 0
    try:
        for ans in kb.ask(args.query, limit=args.limit):
            n += 1
            print(ans)
            if args.proof:
                print(ans.explain(), end="\n\n")
    except DepthLimitExceeded as e:
        print(f"stopped: {e}")
    if n == 0:
        print("false")
    print(f"% {n} answer(s), {kb.stats.calls} goal calls, max depth {kb.stats.max_depth}")


if __name__ == "__main__":
    main()
