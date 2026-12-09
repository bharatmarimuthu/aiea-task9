# The compiled LangGraph graph

Generated with `python -m logic_lm_lg --mermaid`. Solid edges are fixed; dotted edges are conditional (routers in `logic_lm_lg/nodes.py`).

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	retrieve(retrieve)
	grade_documents(grade_documents)
	expand_retrieval(expand_retrieval)
	formulate(formulate)
	solve(solve)
	refine(refine)
	verify(verify)
	answer(answer)
	__end__([<p>__end__</p>]):::last
	__start__ --> retrieve;
	expand_retrieval --> grade_documents;
	formulate --> solve;
	grade_documents -.-> expand_retrieval;
	grade_documents -.-> formulate;
	refine --> solve;
	retrieve --> grade_documents;
	solve -.-> answer;
	solve -.-> refine;
	solve -.-> verify;
	verify -.-> answer;
	verify -.-> formulate;
	answer --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
