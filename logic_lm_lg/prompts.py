"""Prompts for the LangGraph nodes that are new in Task 9.

The formulation (no chain of thought) and self-refinement prompts are reused
from Task 8 (logic_lm_lc.prompts). New here:
  * GRADE    - the relevance judge over retrieved clauses
  * REWRITE  - query rewriting for the second retrieval
  * COT      - chain-of-thought formulation: short reasoning, then "Goal: ..."
  * VERIFY   - self-check that the goal means the same as the question
Every prompt asks for plain text (not JSON / tool calls), so a 3B model can
follow it and LangChain's FakeListChatModel can stand in for it in tests.
"""

from langchain_core.prompts import ChatPromptTemplate

from logic_lm_lc.prompts import FEW_SHOT, FORMULATE_SYSTEM, PREDICATES, _escape

# ------------------------------------------------------------------ relevance judge

GRADE_SYSTEM = """\
You are grading whether clauses from a Prolog knowledge base about gym exercises are \
relevant to a yes/no question. A clause is relevant if a proof of the answer could use it: \
it defines a predicate that matches the question, or it is a fact about an exercise, muscle \
or piece of equipment that the question mentions. A clause about other exercises and other \
predicates is not relevant.
Reply with one line per clause, in order, in the form "<number>: yes" or "<number>: no". \
Write nothing else."""

GRADE_SHOT = (
    "Question: Does the plank work the core?\nClauses:\n"
    "1. targets(plank, core).  % the plank exercise targets (works) the core muscle\n"
    "2. requires_equipment(bench_press, barbell).  % the bench press exercise requires barbell equipment\n"
    "3. exercise(E) :- requires_equipment(E, _).  % E is an exercise if it is listed with some equipment.",
    "1: yes\n2: no\n3: no",
)


def grade_prompt():
    return ChatPromptTemplate.from_messages([
        ("system", GRADE_SYSTEM),
        ("human", _escape(GRADE_SHOT[0])), ("ai", GRADE_SHOT[1]),
        ("human", "Question: {question}\nClauses:\n{clauses}"),
    ])


# ------------------------------------------------------------------ query rewrite

REWRITE_SYSTEM = """\
Rewrite a question about gym exercises so it uses the vocabulary of a Prolog knowledge base. \
Name the predicates and the constants (lowercase with underscores) that the question is about. \
Write one line, nothing else.
Predicates:
{predicates}"""


def rewrite_prompt():
    return ChatPromptTemplate.from_messages([
        ("system", REWRITE_SYSTEM),
        ("human", "Is the plank a good exercise to do at home?"),
        ("ai", "home_workout plank bodyweight_exercise compound_exercise requires_equipment targets"),
        ("human", "{question}"),
    ]).partial(predicates=PREDICATES)


# ------------------------------------------------------------------ chain of thought

COT_SYSTEM = FORMULATE_SYSTEM.replace(
    "Write only the goal on one line, without", "Write the goal without") + """
Think before you answer. Write at most four short numbered reasoning lines:
1. what the question asks, 2. the one predicate that matches it, 3. the constants, \
4. whether the question itself says "not" or "no" (only then use \\+).
Then write the last line as: Goal: <the goal>"""

COT_REASONING = [
    "1. Asks whether the bench press is something other than a bodyweight exercise.\n"
    "2. bodyweight_exercise/1.\n3. bench_press.\n4. The question says \"not\", so negate.",
    "1. Asks whether the push up needs a barbell.\n2. requires_equipment/2.\n"
    "3. push_up, barbell.\n4. No \"not\" in the question, so no negation.",
    "1. Asks whether the bench press works the shoulder muscle.\n2. targets/2.\n"
    "3. bench_press, shoulders.\n4. No negation.",
    "1. Asks whether the bicep curl can be done with only a pull up bar.\n"
    "2. possible_exercises/2 (equipment list).\n3. bicep_curl, [pull_up_bar].\n4. No negation.",
    "1. Asks whether some exercise uses dumbbells and works the biceps.\n"
    "2. muscle_workout/3.\n3. biceps, dumbbell, unknown exercise E.\n4. No negation.",
]


def cot_prompt():
    messages = [("system", COT_SYSTEM)]
    for (q, goal), why in zip(FEW_SHOT, COT_REASONING):
        messages += [("human", _escape(q)), ("ai", _escape(f"{why}\nGoal: {goal}"))]
    messages.append(("human", "{question}"))
    return ChatPromptTemplate.from_messages(messages).partial(predicates=PREDICATES)


# ------------------------------------------------------------------ verify (self-check)

VERIFY_SYSTEM = """\
You check a translation of a yes/no question into a Prolog goal. The goal must be true \
exactly when the answer to the question is yes. Predicates:
{predicates}
If the goal asks the same thing as the question, reply "yes". If it does not (wrong predicate, \
wrong constants, a negation \\+ the question does not ask for, or a missing negation), reply \
"no: " followed by a short reason."""


def verify_prompt():
    return ChatPromptTemplate.from_messages([
        ("system", VERIFY_SYSTEM),
        ("human", "Question: Does the plank work the core?\nGoal: targets(plank, core)"),
        ("ai", "yes"),
        ("human", "Question: Is the push up a compound exercise?\nGoal: \\+ compound_exercise(push_up)"),
        ("ai", "no: the question does not say not, so the goal should not be negated"),
        ("human", "Question: {question}\nGoal: {goal}"),
    ]).partial(predicates=PREDICATES)
