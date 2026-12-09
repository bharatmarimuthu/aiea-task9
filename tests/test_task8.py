"""Offline tests for the Task 8 pipeline: no Ollama needed.

The chat model is LangChain's FakeListChatModel (it replies with a fixed list
of strings) and the embeddings are DeterministicFakeEmbedding, so these tests
check the plumbing, the solver and the self-refinement loop, not the LLM.
"""

import json
import subprocess
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from fol_bc import KB
from logic_lm_lc import build_chain, build_direct_chain, clean_goal, prove_goal, solve
from logic_lm_lc.kb import DEFAULT_KB, kb_documents
from logic_lm_lc.retriever import build_retriever, format_docs

ROOT = Path(__file__).resolve().parent.parent
DATA = json.loads((ROOT / "data" / "gym_test.json").read_text())


def fake_chain(*replies, context_mode="full"):
    llm = FakeListChatModel(responses=list(replies))
    return build_chain(llm, context_mode=context_mode, embeddings=DeterministicFakeEmbedding(size=64))


# ---------------------------------------------------------------- knowledge base

def test_kb_size_meets_task_limits():
    clauses = KB.from_file(DEFAULT_KB).all_clauses()
    facts = [c for c in clauses if not c.body]
    rules = [c for c in clauses if c.body]
    assert 10 <= len(facts) <= 20
    assert 5 <= len(rules) <= 10


def test_one_document_per_clause_with_glosses():
    docs = kb_documents()
    assert len(docs) == 27
    rules = [d for d in docs if d.metadata["kind"] == "rule"]
    assert all("  % " in d.page_content for d in rules)          # every rule has a gloss
    home = next(d for d in docs if d.metadata["predicate"] == "home_workout/1")
    assert "compound exercise that needs only bodyweight" in home.page_content


# ---------------------------------------------------------------- solver

@pytest.mark.parametrize("item", DATA, ids=[d["id"] for d in DATA])
def test_gold_goals_give_gold_answers(item):
    r = solve(item["gold_query"])
    assert r["error"] == ""
    assert r["answer"] is item["answer"]
    assert r["trace"]


def test_true_answer_has_proof_tree():
    r = solve("home_workout(push_up)")
    assert r["answer"] is True
    assert "requires_equipment(push_up,bodyweight)   [fact]" in r["trace"]
    assert "[rule: compound_exercise(E)" in r["trace"]


def test_false_answer_has_fail_trace():
    r = solve("home_workout(plank)")
    assert r["answer"] is False
    assert r["trace"].splitlines()[-1] == "FAIL home_workout(plank)"


def test_existential_goal_reports_witness():
    r = solve("muscle_workout(glutes, barbell, E)")
    assert r["answer"] is True and r["bindings"] == {"E": "barbell_squat"}


@pytest.mark.parametrize("goal,msg", [
    ("target(plank, core)", "procedure target/2 does not exist"),
    ("\\+ upper_body(plank)", "procedure upper_body/1 does not exist"),
    ("muscle_workout(glutes barbell, E)", "syntax error"),
])
def test_errors_match_swi_style(goal, msg):
    r = solve(goal)
    assert r["answer"] is None and msg in r["error"]


def test_gold_labels_agree_with_swi_prolog():
    swipl = subprocess.run(["which", "swipl"], capture_output=True, text=True).stdout.strip()
    if not swipl:
        pytest.skip("swipl not installed")
    for item in DATA:
        out = subprocess.run(
            [swipl, "-q", "-g",
             f"consult('{DEFAULT_KB}'),(({item['gold_query']})->write(true);write(false)),halt"],
            capture_output=True, text=True).stdout.strip()
        assert out == str(item["answer"]).lower(), item["id"]


def test_prove_goal_is_a_langchain_tool():
    assert prove_goal.name == "prove_goal"
    out = prove_goal.invoke({"goal": "push_pull_pair(bench_press, pull_up)"})
    assert out.startswith("true") and "[rule: push_pull_pair" in out


# ---------------------------------------------------------------- chain

@pytest.mark.parametrize("raw,goal", [
    ("compound_exercise(plank).", "compound_exercise(plank)"),
    ("```prolog\n?- targets(X, core).\n```", "targets(X, core)"),
    ("Query:\nhome_workout(push_up)", "home_workout(push_up)"),
    ("Goal: targets(plank, core)", "targets(plank, core)"),
])
def test_clean_goal(raw, goal):
    assert clean_goal(raw) == goal


def test_chain_true_with_trace():
    res = fake_chain("home_workout(push_up)").invoke("Is the push up a good home workout?")
    assert res.answer is True and res.rounds == 0
    assert res.goal == "home_workout(push_up)"
    assert "[fact]" in res.trace and "Answer: true" in res.render()


def test_chain_false_with_trace():
    res = fake_chain("upper_body_exercise(plank)").invoke("Is the plank an upper body exercise?")
    assert res.answer is False
    assert "FAIL upper_body_exercise(plank)" in res.trace


def test_self_refinement_fixes_bad_predicate():
    res = fake_chain("upper_body(pull_up)", "upper_body_exercise(pull_up)").invoke(
        "Is the pull up an upper body exercise?")
    assert res.answer is True and res.rounds == 1
    assert res.errors == ["procedure upper_body/1 does not exist"]


def test_self_refinement_gives_up_after_three_rounds():
    res = fake_chain("bad(", "bad(", "bad(", "bad(").invoke("Is the plank compound?")
    assert res.answer is None and res.rounds == 3
    assert "unknown" in res.render()


def test_rag_context_comes_from_retriever():
    res = fake_chain("compound_exercise(bench_press)", context_mode="rag").invoke(
        "Is the bench press a compound exercise?")
    assert res.answer is True
    assert len(res.context.splitlines()) == 8             # k = 8 clauses retrieved


def test_retriever_context_is_in_file_order():
    retriever = build_retriever(embeddings=DeterministicFakeEmbedding(size=64), k=5)
    docs = retriever.invoke("plank")
    assert len(docs) == 5
    by_line = sorted(docs, key=lambda d: d.metadata["line"])
    assert format_docs(docs).splitlines() == [d.page_content for d in by_line]


def test_direct_baseline_parses_true_false():
    chain = build_direct_chain(FakeListChatModel(responses=["True.", "no", "maybe"]))
    assert [chain.invoke("q") for _ in range(3)] == [True, False, None]
