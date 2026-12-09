"""The state that flows through the LangGraph graph."""

import operator
from dataclasses import dataclass
from typing import Annotated, Optional, TypedDict

from langchain_core.documents import Document

from logic_lm_lc.chain import InferenceResult


@dataclass
class Options:
    """Which Task 9 additions are switched on (the eval's ablations use these)."""
    grade: bool = True          # LLM relevance judge over retrieved clauses
    expand: bool = True         # second retrieval when the kept context is insufficient
    cot: bool = True            # chain-of-thought formulation
    verify: bool = True         # self-check of the goal (lint + LLM judge)
    verify_llm: bool = True     # use the LLM judge in verify (lint always runs)
    k: int = 8                  # clauses per retrieval
    max_retrievals: int = 2     # extra retrieval rounds
    max_refine: int = 3         # self-refinement rounds on solver errors (as in Task 8)
    max_verify: int = 1         # re-formulations after a failed self-check


class GraphState(TypedDict, total=False):
    question: str
    docs: list[Document]            # every clause retrieved so far (no duplicates)
    grades: dict                    # doc line -> "yes" | "no" | "dependency"
    relevant: list[Document]        # clauses kept as context
    retrieval_round: int
    sufficient: bool
    context: str                    # the kept clauses, formatted for the prompt
    reasoning: str                  # chain-of-thought text from formulate
    goal: str
    solved: dict                    # solver.solve() output for the current goal
    refine_round: int
    verify_round: int
    feedback: str                   # why verify rejected the last goal ("" = accepted)
    result: Optional[InferenceResult]
    # appended to by every node (reducer = list/int addition)
    errors: Annotated[list[str], operator.add]
    steps: Annotated[list[str], operator.add]
    llm_calls: Annotated[int, operator.add]


class GraphResult(InferenceResult):
    """Task 8's InferenceResult plus what the graph did to get there."""
    reasoning: str = ""
    steps: list[str] = []
    grades: dict = {}
    retrieval_rounds: int = 0
    verify_feedback: list[str] = []
    llm_calls: int = 0

    def render(self, show_steps=False):
        text = super().render()
        if self.reasoning:
            text = text.replace("\nQuery:", "\nReasoning:\n  " + self.reasoning.replace("\n", "\n  ")
                                + "\nQuery:", 1)
        if show_steps:
            text = "Graph steps:\n" + "\n".join(f"  {i}. {s}" for i, s in enumerate(self.steps, 1)) \
                   + "\n\n" + text
        return text
