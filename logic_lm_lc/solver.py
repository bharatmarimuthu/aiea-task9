"""The symbolic reasoner: run a Prolog goal on the Task 7 fol_bc engine.

This is Logic-LM's "symbolic reasoner" stage. It returns the truth value and
a deduction trace:
  * true  -> the proof tree of the first proof ([fact] / [rule: ...] lines)
  * false -> the CALL / EXIT / FAIL trace, which shows every branch failing
It also reports errors the way SWI-Prolog would (syntax errors, unknown
predicates), because those messages drive Logic-LM's self-refinement step.
"""

import io
from contextlib import redirect_stdout
from functools import lru_cache

from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool

from fol_bc.engine import BUILTINS, KB, DepthLimitExceeded
from fol_bc.logic import ParseError, Struct, Var, parse_query

from .kb import DEFAULT_KB

MAX_TRACE_LINES = 60


@lru_cache(maxsize=None)
def _kb_text(path):
    with open(path) as f:
        return f.read()


def load_kb(path=DEFAULT_KB, trace=False):
    return KB(_kb_text(str(path)), trace=trace)


def _undefined(goal, kb):
    """Yield 'name/arity' for every called predicate the KB does not define."""
    if isinstance(goal, Var) or not isinstance(goal, Struct):
        return
    if goal.key == ("\\+", 1):
        yield from _undefined(goal.args[0], kb)
    elif goal.key not in BUILTINS and goal.key not in kb.clauses:
        yield "%s/%d" % goal.key


def solve(goal, kb_path=DEFAULT_KB):
    """Prove `goal` (a string). Returns a dict with answer, bindings, trace, error."""
    result = {"goal": goal, "answer": None, "bindings": {}, "trace": "", "error": ""}
    kb = load_kb(kb_path)
    try:
        goals, _ = parse_query(goal)
    except (ParseError, ValueError, IndexError) as e:
        result["error"] = f"syntax error: {e}"
        return result
    missing = sorted({m for g in goals for m in _undefined(g, kb)})
    if missing:
        result["error"] = f"procedure {missing[0]} does not exist"
        return result
    try:
        answer = next(kb.ask(goal), None)
        if answer is not None:
            result["answer"] = True
            result["bindings"] = {k: repr(v) for k, v in answer.bindings.items()}
            result["trace"] = answer.explain()
        else:
            result["answer"] = False
            traced = load_kb(kb_path, trace=True)
            buf = io.StringIO()
            with redirect_stdout(buf):
                next(traced.ask(goal), None)
            lines = buf.getvalue().rstrip().splitlines()
            if len(lines) > MAX_TRACE_LINES:
                lines = lines[:MAX_TRACE_LINES] + [f"... ({len(lines) - MAX_TRACE_LINES} more lines)"]
            result["trace"] = "\n".join(lines)
    except (DepthLimitExceeded, TypeError, RecursionError) as e:
        result["answer"] = None
        result["error"] = f"execution error: {e}"
    return result


def solver_runnable(kb_path=DEFAULT_KB):
    """The solver as an LCEL Runnable: goal string -> result dict."""
    return RunnableLambda(lambda goal: solve(goal, kb_path), name="fol_bc_solver")


@tool
def prove_goal(goal: str) -> str:
    """Prove a Prolog goal against the gym knowledge base with the fol_bc
    backward chainer. Returns true/false followed by the deduction trace,
    or an error message."""
    r = solve(goal)
    if r["error"]:
        return f"error: {r['error']}"
    return f"{str(r['answer']).lower()}\n{r['trace']}"
