"""Offline tests for the Task 9 LangGraph pipeline: no Ollama needed.

The chat model is FakeListChatModel, which returns its replies in order, so
each test lists the replies for the LLM calls the graph should make. Most
tests use a stub retriever that returns chosen clauses, so the retrieval loop
is deterministic.
"""

import subprocess
import sys

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from fol_bc.logic import parse_query
from logic_lm_lc.kb import DEFAULT_KB, kb_documents
from logic_lm_lg import Options, build_chain, build_graph
from logic_lm_lg.nodes import (dependency_closure, doc_clause, missing_predicates,
                               parse_grades, parse_verdict, split_cot)

DOCS = kb_documents()


def clauses(*prefixes):
    """KB Documents whose clause text starts with one of the prefixes."""
    return [d for d in DOCS if d.page_content.startswith(prefixes)]


def stub(docs):
    return RunnableLambda(lambda _q: list(docs))


def run(question, replies, docs=None, kb=DEFAULT_KB, **flags):
    llm = FakeListChatModel(responses=list(replies))
    retriever = stub(docs) if docs is not None else None
    chain = build_chain(llm, kb_path=kb, retriever=retriever,
                        embeddings=DeterministicFakeEmbedding(size=64), **flags)
    return chain.invoke(question)


def node_names(result):
    return [s.split(" ")[0].rstrip(":") for s in result.steps]


# ---------------------------------------------------------------- the graph

def test_graph_has_the_nodes_and_loops():
    g = build_graph(FakeListChatModel(responses=["x"]),
                    embeddings=DeterministicFakeEmbedding(size=8)).get_graph()
    assert {"retrieve", "grade_documents", "expand_retrieval", "formulate", "solve",
            "refine", "verify", "answer"} <= set(g.nodes)
    edges = {(e.source, e.target) for e in g.edges}
    for loop in [("expand_retrieval", "grade_documents"), ("grade_documents", "expand_retrieval"),
                 ("refine", "solve"), ("solve", "refine"), ("verify", "formulate")]:
        assert loop in edges


def test_mermaid_cli():
    out = subprocess.run([sys.executable, "-m", "logic_lm_lg", "--mermaid"],
                         capture_output=True, text=True, check=True).stdout
    assert "grade_documents -.-> expand_retrieval" in out


# ---------------------------------------------------------------- parsing LLM replies

@pytest.mark.parametrize("reply,n,want", [
    ("1: yes\n2: no\n3: yes", 3, [True, False, True]),
    ("1. Yes\n2) NO", 2, [True, False]),
    ("**1:** no\n**2:** yes", 2, [False, True]),
    ("yes no no", 3, [True, False, False]),             # no numbers: in order
    ("1: no", 3, [False, True, True]),                  # missing ones are kept
    ("", 2, [True, True]),
])
def test_parse_grades(reply, n, want):
    assert parse_grades(reply, n) == want


@pytest.mark.parametrize("reply,goal", [
    ("1. Asks X.\n2. targets/2.\nGoal: targets(plank, core)", "targets(plank, core)"),
    ("thinking\n**Goal:** `home_workout(push_up).`", "home_workout(push_up)"),
    ("1. ...\nGoal:\n?- compound_exercise(plank).", "compound_exercise(plank)"),
    ("compound_exercise(plank)", "compound_exercise(plank)"),          # no reasoning at all
])
def test_split_cot(reply, goal):
    assert split_cot(reply)[1] == goal


def test_split_cot_keeps_reasoning():
    reasoning, goal = split_cot("1. a\n2. b\nGoal: exercise(plank)")
    assert reasoning == "1. a\n2. b" and goal == "exercise(plank)"


@pytest.mark.parametrize("reply,want", [
    ("yes", (True, "")), ("Yes, it matches.", (True, "")),
    ("no: wrong muscle", (False, "wrong muscle")), ("No - negated", (False, "negated")),
    ("hmm", (True, "")),
])
def test_parse_verdict(reply, want):
    assert parse_verdict(reply) == want


# ---------------------------------------------------------------- sufficiency / dependencies

def test_missing_predicates_of_a_rule():
    assert missing_predicates(clauses("home_workout")) == ["bodyweight_exercise/1",
                                                           "compound_exercise/1"]
    assert missing_predicates(clauses("targets(plank", "requires_equipment(plank")) == []


def test_dependency_closure_of_home_workout():
    (goal,), _ = parse_query("home_workout(plank)")
    keys = dependency_closure([goal.key], [doc_clause(d) for d in DOCS])
    assert keys == {("home_workout", 1), ("bodyweight_exercise", 1), ("compound_exercise", 1),
                    ("requires_equipment", 2), ("targets", 2)}


# ---------------------------------------------------------------- relevance judge

def test_judge_drops_irrelevant_clauses():
    docs = clauses("targets(plank", "requires_equipment(bench_press")   # file order: bench first
    res = run("Does the plank work the core?",
              ["1: no\n2: yes", "Goal: targets(plank, core)", "yes"], docs)
    assert res.answer is True
    assert "bench_press" not in res.context and "targets(plank,core)" in res.context.replace(" ", "")
    assert sorted(res.grades.values()) == ["no", "yes"]
    assert node_names(res) == ["retrieve", "grade_documents", "formulate", "solve", "verify",
                               "answer"]


def test_judge_off_keeps_everything():
    docs = clauses("targets(plank", "requires_equipment(bench_press")
    res = run("Does the plank work the core?", ["Goal: targets(plank, core)", "yes"], docs,
              grade=False)
    assert "bench_press" in res.context and res.llm_calls == 2


def test_everything_judged_irrelevant_falls_back_to_retrieved():
    docs = clauses("targets(plank")
    res = run("Does the plank work the core?",
              ["1: no", "plank core", "Goal: targets(plank, core)", "yes"], docs, max_retrievals=1)
    assert res.answer is True and "targets(plank" in res.context


# ---------------------------------------------------------------- second retrieval

def test_insufficient_context_triggers_expansion_with_dependencies():
    docs = clauses("home_workout", "requires_equipment(plank", "targets(plank")
    res = run("Would the plank count as a good exercise to do at home?",
              ["1: yes\n2: yes\n3: yes",          # judge keeps all three
               "home_workout plank",              # query rewrite (finds nothing new)
               "Goal: home_workout(plank)", "yes"], docs)
    assert node_names(res)[:4] == ["retrieve", "grade_documents", "expand_retrieval",
                                   "grade_documents"]
    assert res.retrieval_rounds == 1
    assert "compound_exercise(E) :-" in res.context and "bodyweight_exercise(E) :-" in res.context
    assert list(res.grades.values()).count("dependency") == 2
    assert res.answer is False and res.trace.splitlines()[-1] == "FAIL home_workout(plank)"


def test_expansion_adds_semantic_hits_and_grades_them():
    first = clauses("upper_body_exercise")
    extra = clauses("member(")
    calls = iter([first, first + extra])            # 1st retrieve, then the rewritten query
    retriever = RunnableLambda(lambda _q: list(next(calls)))
    llm = FakeListChatModel(responses=["1: yes", "upper_body_exercise member", "1: yes\n2: yes",
                                       "Goal: upper_body_exercise(plank)", "yes"])
    res = build_chain(llm, retriever=retriever).invoke("Is the plank an upper body exercise?")
    assert "expand_retrieval" in node_names(res)
    assert "member(X,[_|T]) :-" in res.context.replace(", ", ",")
    assert res.answer is False


def test_retrieval_loop_stops_after_max_rounds(tmp_path):
    kb = tmp_path / "kb.pl"
    kb.write_text("%% p holds when q holds.\np(X) :- q(X).\nr(1).\n")
    docs = [d for d in kb_documents(kb) if d.page_content.startswith("p(")]
    res = run("Is p true of 1?", ["1: yes", "p", "p", "Goal: p(1)"], docs, kb=kb,
              verify=False)
    assert res.retrieval_rounds == 2
    assert node_names(res).count("expand_retrieval") == 2
    assert node_names(res)[-3:] == ["formulate", "solve", "answer"]
    assert res.answer is False                      # q/1 has no clauses, so p(1) fails


# ---------------------------------------------------------------- formulation and refinement

def test_cot_reasoning_is_kept():
    res = run("Is the push up a good home workout?",
              ["", "1. Asks about home workouts.\n2. home_workout/1.\n3. push_up.\n4. No.\n"
                   "Goal: home_workout(push_up)", "yes"], DOCS)
    assert res.goal == "home_workout(push_up)" and res.answer is True
    assert res.reasoning.startswith("1. Asks") and "Reasoning:" in res.render()
    assert "requires_equipment(push_up,bodyweight)   [fact]" in res.trace


def test_self_refinement_fixes_bad_predicate():
    res = run("Is the pull up an upper body exercise?",
              ["upper_body(pull_up)", "upper_body_exercise(pull_up)"],
              grade=False, expand=False, cot=False, verify=False)
    assert res.answer is True and res.rounds == 1
    assert res.errors == ["procedure upper_body/1 does not exist"]


def test_self_refinement_gives_up_after_three_rounds():
    res = run("Is the plank compound?", ["bad(", "bad(", "bad(", "bad("],
              grade=False, expand=False, cot=False, verify=False)
    assert res.answer is None and res.rounds == 3 and len(res.errors) == 4
    assert node_names(res).count("refine") == 3


# ---------------------------------------------------------------- verify (self-check)

def test_verify_lint_rejects_stray_negation_without_llm_call():
    res = run("Does the bicep curl work the chest?",
              ["\\+ targets(bicep_curl, chest)", "targets(bicep_curl, chest)"],
              grade=False, expand=False, cot=False)
    assert res.goal == "targets(bicep_curl, chest)" and res.answer is False
    assert "does not say not" in res.verify_feedback[0]
    assert res.llm_calls == 2                       # two formulations, no judge call


def test_verify_lint_allows_negation_the_question_asks_for():
    res = run("Is the barbell squat not an upper body exercise?",
              ["\\+ upper_body_exercise(barbell_squat)", "yes"],
              grade=False, expand=False, cot=False)
    assert res.answer is True and res.verify_feedback == []


def test_verify_lint_rejects_unknown_constant():
    res = run("Does the plank work the abs?", ["targets(plank, abs)", "targets(plank, core)"],
              grade=False, expand=False, cot=False)
    assert "unknown constant(s) abs" in res.verify_feedback[0]
    assert res.goal == "targets(plank, core)" and res.answer is True


def test_verify_llm_judge_rejection_reformulates_once():
    res = run("Is the push up a compound exercise?",
              ["isolation_exercise(push_up)", "no: asks about compound, not isolation",
               "compound_exercise(push_up)"],
              grade=False, expand=False, cot=False)
    assert res.verify_feedback == ["asks about compound, not isolation"]
    assert res.goal == "compound_exercise(push_up)" and res.answer is True
    assert node_names(res).count("verify") == 1     # max_verify = 1


def test_verify_llm_off_uses_lint_only():
    res = run("Is the push up a compound exercise?", ["compound_exercise(push_up)"],
              grade=False, expand=False, cot=False, verify_llm=False)
    assert res.answer is True and res.llm_calls == 1


# ---------------------------------------------------------------- end to end, real vector store

def test_end_to_end_with_vector_store_and_show_steps():
    res = run("Is the bench press a compound exercise?",
              ["", "Goal: compound_exercise(bench_press)", "yes"], k=27)
    assert res.answer is True and res.retrieval_rounds == 0
    text = res.render(show_steps=True)
    assert text.startswith("Graph steps:") and "verify (lint + LLM judge): accepted" in text
