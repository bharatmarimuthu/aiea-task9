"""Logic-LM prompts as LangChain ChatPromptTemplates.

Ported from my Task 5 prompts (prompts/gym.txt, prompts/self-correct-gym.txt),
changed for yes/no questions and given a {context} slot for retrieved clauses.
The few-shot examples deliberately avoid the newer rules (isolation_exercise,
upper_body_exercise, home_workout, push_pull_pair) so the model has to learn
those from the predicate list and the retrieved clauses.
"""

from langchain_core.prompts import ChatPromptTemplate

PREDICATES = """\
exercise(E) ::: E is an exercise.
requires_equipment(E, Q) ::: Exercise E requires equipment Q (barbell, dumbbell, pull_up_bar, bodyweight).
targets(E, M) ::: Exercise E targets muscle M (chest, triceps, back, biceps, quadriceps, glutes, core).
compound_exercise(E) ::: E targets two or more different muscles.
isolation_exercise(E) ::: E is an exercise that is not compound.
muscle_workout(M, Q, E) ::: Exercise E targets muscle M and uses equipment Q.
possible_exercises(E, L) ::: Exercise E can be done with some equipment in list L.
bodyweight_exercise(E) ::: E needs only bodyweight.
upper_body_exercise(E) ::: E works an upper body muscle.
home_workout(E) ::: E is a compound exercise that needs only bodyweight.
push_pull_pair(P, Q) ::: P is a chest (push) exercise and Q is a back (pull) exercise."""

FORMULATE_SYSTEM = """\
You are given a Prolog knowledge base about gym exercises and a yes/no question. \
Translate the question into ONE Prolog goal. The goal is true exactly when the answer is yes.
Rules:
1) Use only the predicates listed below. Prefer the single predicate that matches the question.
2) Constants are lowercase with underscores (bench_press, pull_up_bar). Lists use square brackets.
3) For "is there an exercise that ..." questions, use the variable E for the unknown exercise.
4) Use \\+ only when the question itself says "not" or "no"; otherwise never negate. Write only the goal on one line, without "?-" and without a final period.
Predicates:
{predicates}
Relevant knowledge base clauses:
{context}"""

FEW_SHOT = [
    ("Is the bench press not a bodyweight exercise?", "\\+ bodyweight_exercise(bench_press)"),
    ("Does the push up require a barbell?", "requires_equipment(push_up, barbell)"),
    ("Does the bench press work the shoulders?", "targets(bench_press, shoulders)"),
    ("If I only have a pull up bar, can I do the bicep curl?",
     "possible_exercises(bicep_curl, [pull_up_bar])"),
    ("Is there a dumbbell exercise that works the biceps?", "muscle_workout(biceps, dumbbell, E)"),
]


def _escape(s):
    return s.replace("{", "{{").replace("}", "}}")


def formulate_prompt():
    messages = [("system", FORMULATE_SYSTEM)]
    for q, a in FEW_SHOT:
        messages += [("human", _escape(q)), ("ai", _escape(a))]
    messages.append(("human", "{question}"))
    return ChatPromptTemplate.from_messages(messages).partial(predicates=PREDICATES)


REFINE_SYSTEM = """\
Task: a Prolog goal written for a question failed to run. Given the question, the \
goal and the error message, output the corrected goal. Use only these predicates:
{predicates}
Relevant knowledge base clauses:
{context}
Write only the corrected goal on one line, without "?-" and without a final period."""

REFINE_SHOT = [
    ("Question: Does the pull up target the biceps?\nGoal: target(pull_up, biceps)\n"
     "Error: procedure target/2 does not exist", "targets(pull_up, biceps)"),
    ("Question: Is there a barbell exercise that targets the glutes?\n"
     "Goal: muscle_workout(glutes barbell, E)\nError: syntax error: expected ')'",
     "muscle_workout(glutes, barbell, E)"),
]


def refine_prompt():
    messages = [("system", REFINE_SYSTEM)]
    for q, a in REFINE_SHOT:
        messages += [("human", _escape(q)), ("ai", _escape(a))]
    messages.append(("human", "Question: {question}\nGoal: {goal}\nError: {error}"))
    return ChatPromptTemplate.from_messages(messages).partial(predicates=PREDICATES)


DIRECT_SYSTEM = """\
You are given a knowledge base about gym exercises and a yes/no question. \
Answer using only the knowledge base. Reply with exactly one word: true or false.
Knowledge base:
{context}"""


def direct_prompt():
    return ChatPromptTemplate.from_messages([("system", DIRECT_SYSTEM), ("human", "{question}")])
