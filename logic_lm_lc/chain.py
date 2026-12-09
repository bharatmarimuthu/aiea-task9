"""Logic-LM (Pan et al., 2023) rebuilt as a LangChain (LCEL) pipeline.

    question
      -> RAG context      retriever over KB clauses        (Task 8 addition)
      -> formulation      prompt | chat model | clean_goal  (Logic-LM stage 1)
      -> symbolic solve   fol_bc backward chainer           (Logic-LM stage 2)
      -> self-refinement  error message -> refine prompt -> retry, up to 3 rounds
      -> InferenceResult  answer true/false + deduction trace (stage 3)
"""

import re
from typing import Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from pydantic import BaseModel

from .kb import DEFAULT_KB
from .prompts import direct_prompt, formulate_prompt, refine_prompt
from .retriever import context_runnable
from .solver import solve

DEFAULT_MODEL = "llama3.2"


class InferenceResult(BaseModel):
    question: str
    goal: str
    answer: Optional[bool]          # None if no goal could be executed
    trace: str
    bindings: dict = {}
    rounds: int = 0                 # self-refinement rounds used
    errors: list[str] = []
    context: str = ""

    def render(self):
        ans = "unknown (no goal could be executed)" if self.answer is None else str(self.answer).lower()
        lines = [f"Question: {self.question}", f"Query: {self.goal}", f"Answer: {ans}"]
        if self.bindings:
            lines.append("Witness: " + ", ".join(f"{k} = {v}" for k, v in self.bindings.items()))
        if self.rounds:
            lines.append(f"Self-refinement rounds: {self.rounds} ({'; '.join(self.errors)})")
        lines += ["Trace:" if self.answer is not False else "Trace (every branch fails):", self.trace]
        return "\n".join(lines)


def clean_goal(text):
    """Pull one Prolog goal out of a chat reply (code fences, 'Query:', '?-', '.')."""
    text = re.sub(r"```[a-z]*", "", text)
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    lines = [l for l in lines if not re.fullmatch(r"(query|goal)\s*:?", l, re.I)]
    goal = lines[0] if lines else ""
    goal = re.sub(r"^(query|goal)\s*:\s*", "", goal, flags=re.I)
    goal = goal.removeprefix("?-").strip().strip("`").strip()
    return goal.rstrip(".").strip()


def default_llm(model=DEFAULT_MODEL):
    from langchain_ollama import ChatOllama
    return ChatOllama(model=model, temperature=0)


def build_chain(llm=None, context_mode="rag", kb_path=DEFAULT_KB, embeddings=None,
                k=8, max_rounds=3):
    """Return a Runnable: question (str) -> InferenceResult."""
    llm = llm or default_llm()
    to_goal = StrOutputParser() | RunnableLambda(clean_goal)
    formulate = formulate_prompt() | llm | to_goal
    refine = refine_prompt() | llm | to_goal

    retrieve = RunnableParallel(
        question=RunnablePassthrough(),
        context=context_runnable(context_mode, kb_path, embeddings, k),
    )

    def reason(state):
        goal, errors = state["goal"], []
        r = solve(goal, kb_path)
        while r["error"] and len(errors) < max_rounds:
            errors.append(r["error"])
            goal = refine.invoke({"question": state["question"], "context": state["context"],
                                  "goal": goal, "error": r["error"]})
            r = solve(goal, kb_path)
        if r["error"]:
            errors.append(r["error"])
        return InferenceResult(
            question=state["question"], goal=goal, answer=r["answer"],
            trace=r["trace"] or f"error: {r['error']}", bindings=r["bindings"],
            rounds=min(len(errors), max_rounds), errors=errors, context=state["context"])

    return (retrieve
            | RunnablePassthrough.assign(goal=formulate)
            | RunnableLambda(reason, name="solve_and_self_refine"))


def build_direct_chain(llm=None, kb_path=DEFAULT_KB):
    """Baseline: the LLM answers true/false from the whole KB, no solver."""
    llm = llm or default_llm()

    def parse(text):
        t = text.strip().lower()
        if t.startswith(("true", "yes")):
            return True
        if t.startswith(("false", "no")):
            return False
        return None

    return (RunnableParallel(question=RunnablePassthrough(),
                             context=context_runnable("full", kb_path))
            | direct_prompt() | llm | StrOutputParser() | RunnableLambda(parse))
