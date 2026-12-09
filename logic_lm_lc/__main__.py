"""python -m logic_lm_lc "Is the push up a good home workout?" [--context rag|full|none]"""

import argparse

from .chain import DEFAULT_MODEL, build_chain, default_llm
from .kb import DEFAULT_KB


def add_args(ap):
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Ollama chat model")
    ap.add_argument("--context", default="rag", choices=["rag", "full", "none"],
                    help="rag: retrieved clauses; full: whole KB; none: predicate list only")
    ap.add_argument("--k", type=int, default=8, help="clauses to retrieve")
    ap.add_argument("--show-context", action="store_true", help="print the retrieved clauses")


def run(question, kb=DEFAULT_KB, model=DEFAULT_MODEL, context="rag", k=8, show_context=False):
    chain = build_chain(default_llm(model), context_mode=context, kb_path=kb, k=k)
    result = chain.invoke(question)
    if show_context:
        print("Retrieved context:\n" + result.context + "\n")
    print(result.render())
    return result


def main():
    ap = argparse.ArgumentParser(prog="python -m logic_lm_lc", description=__doc__)
    ap.add_argument("question")
    ap.add_argument("--kb", default=str(DEFAULT_KB))
    add_args(ap)
    a = ap.parse_args()
    run(a.question, a.kb, a.model, a.context, a.k, a.show_context)


if __name__ == "__main__":
    main()
