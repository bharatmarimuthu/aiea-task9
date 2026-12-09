"""The nodes and routers of the Logic-LM graph.

Each node takes the current GraphState and returns the keys it changes.
`steps`, `errors` and `llm_calls` are reducer fields: a node returns only
its own additions and LangGraph appends / adds them.
"""

import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

from fol_bc.engine import BUILTINS
from fol_bc.logic import ParseError, Struct, parse_program, parse_query
from logic_lm_lc.chain import clean_goal
from logic_lm_lc.kb import kb_documents
from logic_lm_lc.prompts import formulate_prompt, refine_prompt
from logic_lm_lc.retriever import format_docs
from logic_lm_lc.solver import solve

from .prompts import cot_prompt, grade_prompt, rewrite_prompt, verify_prompt
from .state import GraphResult

NEGATION = re.compile(
    r"\b(not|no|never|none|without|isn't|doesn't|don't|can't|cannot|aren't|won't)\b", re.I)


# ------------------------------------------------------------------ clause helpers

def line_of(doc):
    return doc.metadata["line"]


def doc_clause(doc):
    """The parsed clause in a KB Document (its text before the '  % gloss')."""
    return parse_program(doc.page_content.split("  %")[0])[0]


def called_predicates(goals):
    """Predicate keys a list of goals calls (through \\+, skipping builtins)."""
    for g in goals:
        if not isinstance(g, Struct):
            continue
        if g.key == ("\\+", 1):
            yield from called_predicates([g.args[0]])
        elif g.key not in BUILTINS:
            yield g.key


def missing_predicates(docs):
    """Predicates that the rules in `docs` call but no clause in `docs` defines."""
    clauses = [doc_clause(d) for d in docs]
    defined = {c.head.key for c in clauses}
    needed = {k for c in clauses for k in called_predicates(c.body)}
    return sorted("%s/%d" % k for k in needed - defined)


def dependency_closure(keys, clauses):
    """All predicate keys reachable from `keys` through rule bodies."""
    by_key = {}
    for c in clauses:
        by_key.setdefault(c.head.key, []).append(c)
    seen, todo = set(), list(keys)
    while todo:
        k = todo.pop()
        if k in seen:
            continue
        seen.add(k)
        for c in by_key.get(k, ()):
            todo.extend(called_predicates(c.body))
    return seen


def atoms(term, acc=None):
    """Constant names (atoms) in a term, ignoring the list constructors."""
    acc = set() if acc is None else acc
    if isinstance(term, Struct):
        if not term.args and term.functor != "[]":
            acc.add(term.functor)
        for a in term.args:
            atoms(a, acc)
    return acc


# ------------------------------------------------------------------ parsing LLM replies

def parse_grades(reply, n):
    """'1: yes\\n2: no ...' -> [True, False, ...] (length n). Unclear clauses are kept."""
    verdicts = {}
    for num, word in re.findall(r"(\d+)\s*[:.)\-]?\s*\**\s*(yes|no)\b", reply, re.I):
        verdicts.setdefault(int(num), word.lower() == "yes")
    if not verdicts:   # no numbers: take bare yes/no words in order
        words = re.findall(r"\b(yes|no)\b", reply, re.I)
        verdicts = {i: w.lower() == "yes" for i, w in enumerate(words, 1)}
    return [verdicts.get(i, True) for i in range(1, n + 1)]


def split_cot(text):
    """Chain-of-thought reply -> (reasoning, goal). The goal is on the last 'Goal:' line."""
    lines = [l.rstrip() for l in re.sub(r"```[a-z]*", "", text).splitlines() if l.strip()]
    for i in range(len(lines) - 1, -1, -1):
        m = re.match(r"^\s*\**\s*(?:final\s+)?goal\s*\**\s*:\s*\**\s*(.*)$", lines[i], re.I)
        if m:
            rest = m.group(1).strip() or (lines[i + 1] if i + 1 < len(lines) else "")
            return "\n".join(lines[:i]).strip(), clean_goal(rest.strip("*` "))
    if not lines:
        return "", ""
    return "\n".join(lines[:-1]).strip(), clean_goal(lines[-1])


def parse_verdict(reply):
    """'yes' -> (True, ''); 'no: reason' -> (False, reason). Unclear replies count as yes."""
    t = reply.strip().strip("*").strip()
    if re.match(r"no\b", t, re.I):
        return False, re.sub(r"^no\b[\s:,.\-]*", "", t, flags=re.I).strip()
    return True, ""


# ------------------------------------------------------------------ the nodes

class Nodes:
    def __init__(self, llm, retriever, kb_path, opts):
        self.retriever, self.kb_path, self.opts = retriever, kb_path, opts
        self.kb_docs = kb_documents(kb_path)
        self.kb_atoms = set()
        for d in self.kb_docs:
            c = doc_clause(d)
            for t in (c.head, *c.body):
                atoms(t, self.kb_atoms)
        text = StrOutputParser()
        self.grader = grade_prompt() | llm | text
        self.rewriter = rewrite_prompt() | llm | text
        self.cot = cot_prompt() | llm | text
        self.plain = formulate_prompt() | llm | text | RunnableLambda(clean_goal)
        self.refiner = refine_prompt() | llm | text | RunnableLambda(clean_goal)
        self.verifier = verify_prompt() | llm | text

    # 1. RAG ------------------------------------------------------------------
    def retrieve(self, s):
        docs = self.retriever.invoke(s["question"])
        return {"docs": docs, "grades": {}, "relevant": [], "retrieval_round": 0,
                "refine_round": 0, "verify_round": 0, "feedback": "", "goal": "",
                "steps": [f"retrieve: top {len(docs)} clauses"]}

    # 2. relevance judge --------------------------------------------------------
    def grade_documents(self, s):
        grades = dict(s["grades"])
        todo = [d for d in s["docs"] if line_of(d) not in grades]
        calls = 0
        if todo and self.opts.grade:
            clauses = "\n".join(f"{i}. {d.page_content}" for i, d in enumerate(todo, 1))
            verdicts = parse_grades(self.grader.invoke({"question": s["question"],
                                                        "clauses": clauses}), len(todo))
            calls = 1
        else:
            verdicts = [True] * len(todo)
        for d, ok in zip(todo, verdicts):
            grades[line_of(d)] = "yes" if ok else "no"
        relevant = sorted((d for d in s["docs"] if grades[line_of(d)] != "no"), key=line_of)
        missing = missing_predicates(relevant)
        dropped = [doc_clause(d) for d in todo if grades[line_of(d)] == "no"]
        step = f"grade_documents: kept {len(relevant)} of {len(s['docs'])} clauses"
        if dropped:
            step += "; judged irrelevant: " + ", ".join(repr(c.head) for c in dropped)
        if missing:
            step += "; kept rules call undefined " + ", ".join(missing)
        return {"grades": grades, "relevant": relevant,
                "sufficient": bool(relevant) and not missing,
                "llm_calls": calls, "steps": [step]}

    def route_after_grade(self, s):
        if s["sufficient"] or not self.opts.expand or s["retrieval_round"] >= self.opts.max_retrievals:
            return "formulate"
        return "expand_retrieval"

    # 3. more knowledge: a second retrieval ---------------------------------------
    def expand_retrieval(self, s):
        grades, docs = dict(s["grades"]), list(s["docs"])
        seen = {line_of(d) for d in docs}
        # (a) symbolic: clauses that define predicates the kept rules call
        missing = set(missing_predicates(s["relevant"]))
        deps = [d for d in self.kb_docs if d.metadata["predicate"] in missing]
        for d in deps:
            grades[line_of(d)] = "dependency"    # relevant by construction
            if line_of(d) not in seen:
                docs.append(d)
                seen.add(line_of(d))
        # (b) semantic: rewrite the question into KB vocabulary and search again
        query = self.rewriter.invoke({"question": s["question"]}).strip().splitlines()
        query = query[0] if query else s["question"]
        new = [d for d in self.retriever.invoke(query) if line_of(d) not in seen]
        docs += new
        return {"docs": docs, "grades": grades, "retrieval_round": s["retrieval_round"] + 1,
                "llm_calls": 1,
                "steps": [f"expand_retrieval: +{len(deps)} dependency clauses for "
                          f"{', '.join(sorted(missing)) or 'nothing'}; rewritten query "
                          f"'{query}' found {len(new)} new clauses"]}

    # 4. formulation (chain of thought) ---------------------------------------------
    def formulate(self, s):
        context = format_docs(s["relevant"] or s["docs"]) or "(none)"
        question = s["question"]
        if s.get("feedback"):
            question += (f"\n(A previous goal, {s['goal']}, was rejected: {s['feedback']}. "
                         "Write a corrected goal.)")
        if self.opts.cot:
            reasoning, goal = split_cot(self.cot.invoke({"question": question, "context": context}))
        else:
            reasoning, goal = "", self.plain.invoke({"question": question, "context": context})
        label = "formulate (chain of thought)" if self.opts.cot else "formulate"
        return {"goal": goal, "reasoning": reasoning, "context": context, "refine_round": 0,
                "llm_calls": 1, "steps": [f"{label}: {goal}"]}

    # 5. symbolic solver ------------------------------------------------------------
    def solve(self, s):
        r = solve(s["goal"], self.kb_path)
        out = "error: " + r["error"] if r["error"] else str(r["answer"]).lower()
        update = {"solved": r, "steps": [f"solve (fol_bc): {s['goal']} -> {out}"]}
        if r["error"]:
            update["errors"] = [r["error"]]
        return update

    def route_after_solve(self, s):
        if s["solved"]["error"]:
            return "refine" if s["refine_round"] < self.opts.max_refine else "answer"
        if self.opts.verify and s["verify_round"] < self.opts.max_verify:
            return "verify"
        return "answer"

    # 6. self-refinement on solver errors (Task 8's loop, now a graph cycle) -----------
    def refine(self, s):
        goal = self.refiner.invoke({"question": s["question"], "context": s["context"],
                                    "goal": s["goal"], "error": s["solved"]["error"]})
        return {"goal": goal, "refine_round": s["refine_round"] + 1, "llm_calls": 1,
                "steps": [f"refine (round {s['refine_round'] + 1}): {goal}"]}

    # 7. self-check: does the goal mean what the question asks? -------------------------
    def lint(self, question, goal):
        problems = []
        if "\\+" in goal and not NEGATION.search(question):
            problems.append("the goal negates with \\+ but the question does not say not or no")
        try:
            goals, _ = parse_query(goal)
        except (ParseError, ValueError, IndexError):
            return problems
        unknown = set().union(*(atoms(g) for g in goals)) - self.kb_atoms - {"\\+"}
        if unknown:
            problems.append(f"unknown constant(s) {', '.join(sorted(unknown))}; the knowledge base "
                            f"only knows {', '.join(sorted(self.kb_atoms))}")
        return problems

    def verify(self, s):
        problems, calls, how = self.lint(s["question"], s["goal"]), 0, "lint"
        if not problems and self.opts.verify_llm:
            ok, reason = parse_verdict(self.verifier.invoke({"question": s["question"],
                                                             "goal": s["goal"]}))
            calls, how = 1, "lint + LLM judge"
            if not ok:
                problems.append(reason or "the goal does not ask the same thing as the question")
        feedback = "; ".join(problems)
        return {"feedback": feedback, "verify_round": s["verify_round"] + 1, "llm_calls": calls,
                "steps": [f"verify ({how}): " + (f"rejected: {feedback}" if feedback else "accepted")]}

    def route_after_verify(self, s):
        return "formulate" if s["feedback"] else "answer"

    # 8. result ------------------------------------------------------------------
    def answer(self, s):
        r = s["solved"]
        steps = s.get("steps", []) + ["answer"]
        by_line = {line_of(d): d.page_content.split("  %")[0] for d in s["docs"]}
        rejections = [st.split("rejected: ", 1)[1] for st in steps
                      if st.startswith("verify") and "rejected: " in st]
        result = GraphResult(
            question=s["question"], goal=s["goal"], answer=r["answer"],
            trace=r["trace"] or f"error: {r['error']}", bindings=r["bindings"],
            rounds=sum(st.startswith("refine") for st in steps), errors=s.get("errors", []),
            context=s.get("context", ""), reasoning=s.get("reasoning", ""), steps=steps,
            grades={by_line[k]: v for k, v in sorted(s["grades"].items())},
            retrieval_rounds=s["retrieval_round"], verify_feedback=rejections,
            llm_calls=s.get("llm_calls", 0))
        return {"result": result, "steps": ["answer"]}
