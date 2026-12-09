# Task 9: Logic-LM on LangGraph, with a relevance judge and self-refinement

This repo moves my Task 8 pipeline ([aiea-task8](https://github.com/bharatmarimuthu/aiea-task8)) from a
linear **LangChain** chain to a **LangGraph** state graph, and uses the graph's loops to add three things:

1. **A relevance judge.** After RAG pulls clauses from the Prolog knowledge base, an LLM grades each
   clause as relevant or not, and only the relevant ones go into the prompt.
2. **More knowledge when the context is not enough.** If the kept rules call predicates that nothing in
   the context defines, the graph retrieves again: it adds the clauses those rules depend on, and it
   searches again with the question rewritten into the KB's vocabulary.
3. **Chain of thought and a self-check.** The LLM reasons in a few numbered lines before writing the
   Prolog goal. After solving, a verify step checks that the goal means what the question asks, and if
   not it sends the reason back for one more try.

As in Task 8, the goal is proved by **`fol_bc`, the backward chainer I wrote in Task 7**, and every answer
comes with a logical trace: the proof tree when true, the CALL/EXIT/FAIL log when false.

```
$ python -m fol_bc kb/gym.pl --nl "Would the plank count as a good exercise to do at home?" --show-steps
Graph steps:
  1. retrieve: top 8 clauses
  2. grade_documents: kept 6 of 8 clauses; judged irrelevant: requires_equipment(pull_up,pull_up_bar), ...;
     kept rules call undefined bodyweight_exercise/1, compound_exercise/1, member/2
  3. expand_retrieval: +4 dependency clauses for bodyweight_exercise/1, compound_exercise/1, member/2;
     rewritten query 'home_workout plank bodyweight_exercise ...' found 5 new clauses
  4. grade_documents: kept 12 of 17 clauses; ...
  5. formulate (chain of thought): home_workout(plank)
  6. solve (fol_bc): home_workout(plank) -> false
  ...
Query: home_workout(plank)
Answer: false
Trace (every branch fails):
CALL home_workout(plank)
  CALL bodyweight_exercise(plank)
  ...
  CALL compound_exercise(plank)
    ...
    FAIL core\=core
  FAIL compound_exercise(plank)
FAIL home_workout(plank)
```

## Tutorial

### 1. Set up

You need [Ollama](https://ollama.com) running locally. SWI-Prolog is only used to cross-check the test labels.

```bash
conda create -n task9 python=3.12 -y && conda activate task9
pip install -r requirements.txt        # langchain, langchain-ollama, langgraph, pytest
ollama pull llama3.2                   # chat model
ollama pull nomic-embed-text           # embedding model for RAG
```

### 2. The knowledge base: `kb/gym.pl`

The same gym KB as Task 8: **17 facts** (`requires_equipment/2`, `targets/2`, `member/2` base case) and
**10 rules** (`exercise`, `compound_exercise`, `isolation_exercise` with negation as failure,
`muscle_workout`, `possible_exercises`, `bodyweight_exercise`, `upper_body_exercise`, `home_workout`,
`push_pull_pair`, recursive `member`). Each rule has a `%%` plain-English gloss that the retriever indexes.

### 3. From a LangChain chain to a LangGraph graph

Task 8's chain was `retrieve | formulate | solve_and_self_refine`, with the self-refinement loop hidden
inside one Python `while`. In LangGraph every stage is a **node** that reads and updates a shared
`GraphState` (a `TypedDict` in `logic_lm_lg/state.py`), and every loop is an explicit **conditional edge**:

```mermaid
graph TD;
  START([start]) --> retrieve --> grade_documents
  grade_documents -. sufficient .-> formulate
  grade_documents -. insufficient .-> expand_retrieval --> grade_documents
  formulate --> solve
  solve -. error .-> refine --> solve
  solve -. ok .-> verify
  solve -. gave up .-> answer
  verify -. rejected .-> formulate
  verify -. accepted .-> answer --> END([end])
```

(`python -m logic_lm_lg --mermaid` prints the diagram LangGraph generates from the compiled graph; it is
saved in [`docs/graph.md`](docs/graph.md).)

| Node | What it does | New in Task 9? |
|---|---|---|
| `retrieve` | top-k (k=8) clauses from an `InMemoryVectorStore` of the KB (Task 8's retriever) | migrated |
| `grade_documents` | **relevance judge**: one LLM call grades every new clause `yes`/`no`; then a symbolic **sufficiency** check: do the kept clauses define every predicate the kept rules call? | new |
| `expand_retrieval` | **second retrieval**: (a) the clauses that define the missing predicates (dependency closure, exact), (b) the LLM rewrites the question into KB vocabulary and the vector store is searched again; new clauses go back to the judge. At most 2 rounds | new |
| `formulate` | **chain of thought**: four short reasoning lines (what is asked, which predicate, which constants, is there a "not"), then `Goal: ...` | new (Task 8 wrote the goal directly) |
| `solve` | `fol_bc` proves the goal: answer + proof tree / FAIL trace, or a SWI-style error | migrated |
| `refine` | Logic-LM **self-refinement**: the solver's error goes back to the LLM, at most 3 rounds | migrated (now a graph cycle) |
| `verify` | **self-check**: a lint (a `\+` the question never asked for, constants the KB does not know) then an LLM judge ("does this goal ask the same thing?"). A rejection sends the reason to `formulate` once | new |
| `answer` | builds a `GraphResult`: goal, true/false, trace, kept context, judge grades, every step taken, LLM-call count | migrated |

The routers (`route_after_grade`, `route_after_solve`, `route_after_verify` in `logic_lm_lg/nodes.py`)
are plain Python functions over the state, so every loop has a hard cap and the graph always ends.

All LLM replies are plain text (`1: yes`, `Goal: ...`, `no: reason`), not JSON or tool calls. That keeps a
3B model on track, and it lets LangChain's `FakeListChatModel` stand in for the LLM in the tests.

Each addition can be switched off (`Options(grade=..., expand=..., cot=..., verify=..., verify_llm=...)`),
so the evaluation's ablations all run on the same graph.

### 4. Run it

```bash
# through my engine's CLI (now runs the LangGraph pipeline; --engine chain runs Task 8's)
python -m fol_bc kb/gym.pl --nl "Is the push up a good home workout?" --show-steps
# the graph directly, with the context the judge kept
python -m logic_lm_lg "Can I work my biceps using just a pull up bar?" --show-steps --show-context
# turn parts off
python -m logic_lm_lg "Is the plank an upper body exercise?" --no-verify --no-cot
# the plain engine, as in Task 7
python -m fol_bc kb/gym.pl "home_workout(X)" --proof
```

From Python:

```python
from logic_lm_lg import build_chain, build_graph, Options
result = build_chain().invoke("Is the bench press a compound exercise?")
print(result.render(show_steps=True))
print(result.grades)          # clause -> yes / no / dependency
graph = build_graph(options=Options(verify_llm=False))   # the compiled StateGraph
final_state = graph.invoke({"question": "Is the plank an isolation exercise?"})
```

### 5. Test and evaluate

```bash
pytest -q                  # 80 offline tests, no Ollama needed
python eval.py --mode all  # live, llama3.2
```

**`pytest`** (no LLM: `FakeListChatModel` and fake embeddings) covers:
- the compiled graph: all 8 nodes and the 3 loops are there; `--mermaid` works;
- parsing the judge's grades, chain-of-thought replies and verify verdicts, including messy output;
- the relevance judge dropping clauses, falling back when it drops everything, and turning it off;
- the sufficiency check sending the graph to `expand_retrieval`, which adds the dependency clauses
  (`bodyweight_exercise`, `compound_exercise` for `home_workout`) and grades the new semantic hits;
- the retrieval loop stopping after 2 rounds;
- self-refinement fixing a bad predicate, and giving up after 3 rounds;
- verify rejecting a stray `\+` (lint, no LLM call), allowing a `\+` the question asks for, rejecting an
  unknown constant, and re-formulating once after the LLM judge says no;
- Task 8's suite: KB size limits, all 24 gold goals proved by `fol_bc`, every label cross-checked against
  SWI-Prolog, proof and FAIL traces, SWI-style errors.

**`eval.py`** runs `data/gym_test.json`: Task 8's 16 questions plus 8 new ones worded indirectly ("Could I
train my back with no equipment other than my own body?", "Does the barbell squat only hit a single muscle
group?"). It also scores the **context** the LLM saw against the gold context, the predicates in the
dependency closure of the gold goal: *recall* = share of needed predicates present, *precision* = share of
present predicates that were needed.

### Results (llama3.2, temperature 0, 24 questions, one run)

| Mode | Acc. | Task 8 set (16) | Hard set (8) | Goal = gold | Context recall | Context precision | Clauses in prompt | LLM calls / Q |
|---|---|---|---|---|---|---|---|---|
| Direct LLM answer, no solver | 67% | 75% | 50% | – | – | – | 27 | 1 |
| Task 8 LangChain chain (RAG) | 88% | 88% | 88% | 75% | 65% | 56% | 8.0 | 1 |
| LangGraph, additions off | 88% | 88% | 88% | 75% | 65% | 56% | 8.0 | 1.0 |
| + relevance judge | 88% | 94% | 75% | 79% | 52% | 58% | 3.6 | 2.2 |
| + second retrieval | **92%** | **100%** | 75% | 79% | **77%** | 59% | 8.4 | 3.4 |
| + chain of thought | **92%** | **100%** | 75% | **88%** | 77% | 59% | 8.4 | 3.4 |
| + verify, lint + LLM judge (all on) | 83% | 81% | 88% | 79% | 77% | 59% | 8.4 | 5.3 |
| + verify, lint only | **92%** | **100%** | 75% | **88%** | 77% | 59% | 8.4 | 3.4 |

What the numbers say:
- **The migration is faithful.** With the additions off, the graph gives the same answers and goals as the
  Task 8 chain on all 24 questions.
- **The relevance judge cuts the prompt from 8 clauses to 3.6, but is too strict.** Context recall drops from
  65% to 52%. It removed the distractors behind Task 8's two stray-negation errors (both fixed), but on two
  existential questions the model then wrote a whole rule instead of a goal.
- **The second retrieval repairs that.** The symbolic check found missing definitions on 15 of 24 questions;
  adding the dependency clauses and re-querying raised context recall to 77% and gave 100% on the Task 8 set.
- **Chain of thought** does not change accuracy, but more goals match the gold goal exactly (79% to 88%).
- **The LLM self-check hurts with a 3B model.** It rejected 20 of 24 goals, most of them correct (it called
  `compound_exercise(bench_press)` "the opposite" of the question), and the re-formulations were worse:
  83%. The lint alone never fired, because with chain of thought the model no longer adds a stray `\+`.
- **Remaining errors** (best modes): "Does the barbell squat only hit a single muscle group?" is formulated as
  `compound_exercise(barbell_squat)`, the opposite question, in every mode; and the model swapped the
  arguments in `targets(biceps, pull_up_bar)`.
- **Caveats:** 24 questions, one run; one question is about 4 points.

The per-question goals, graph steps, judge grades and traces are in `outputs/`.

## Layout

```
fol_bc/        Task 7 backward chainer; --nl runs the graph (or --engine chain for Task 8)
logic_lm_lg/   Task 9: state.py, prompts.py, nodes.py, graph.py, CLI
logic_lm_lc/   Task 8 LangChain pipeline (baseline; its retriever, solver and prompts are reused)
kb/gym.pl      knowledge base (17 facts, 10 rules)
data/          24 test questions with gold goals and labels
eval.py        live evaluation and ablations
tests/         offline pytest suites (Task 8 + graph)
docs/graph.md  Mermaid diagram generated from the compiled graph
outputs/       eval results (JSON, per question: goal, steps, judge grades, trace)
```
