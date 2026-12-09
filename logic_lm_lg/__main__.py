"""python -m logic_lm_lg "Is the plank a good home workout?" [--show-steps] [--no-cot ...]"""

import argparse

from logic_lm_lc.chain import DEFAULT_MODEL, default_llm
from logic_lm_lc.kb import DEFAULT_KB

from .graph import build_chain, mermaid
from .state import Options


def add_args(ap):
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Ollama chat model")
    ap.add_argument("--k", type=int, default=8, help="clauses per retrieval")
    ap.add_argument("--show-steps", action="store_true", help="print every node the graph ran")
    ap.add_argument("--show-context", action="store_true", help="print the clauses kept as context")
    for flag, what in [("grade", "the relevance judge"), ("expand", "the second retrieval"),
                       ("cot", "chain-of-thought formulation"), ("verify", "the self-check")]:
        ap.add_argument(f"--no-{flag}", action="store_true", help=f"turn off {what}")


def options_from(a):
    return Options(grade=not a.no_grade, expand=not a.no_expand, cot=not a.no_cot,
                   verify=not a.no_verify, k=a.k)


def run(question, a, kb=DEFAULT_KB):
    result = build_chain(default_llm(a.model), kb_path=kb, options=options_from(a)).invoke(question)
    if a.show_context:
        print("Context kept by the relevance judge:\n" + result.context + "\n")
    print(result.render(show_steps=a.show_steps))
    return result


def main():
    ap = argparse.ArgumentParser(prog="python -m logic_lm_lg", description=__doc__)
    ap.add_argument("question", nargs="?")
    ap.add_argument("--kb", default=str(DEFAULT_KB))
    ap.add_argument("--mermaid", action="store_true", help="print the graph as Mermaid and exit")
    add_args(ap)
    a = ap.parse_args()
    if a.mermaid:
        print(mermaid())
        return
    if not a.question:
        ap.error("give a QUESTION (or --mermaid)")
    run(a.question, a, a.kb)


if __name__ == "__main__":
    main()
