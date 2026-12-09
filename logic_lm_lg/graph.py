"""Logic-LM (Pan et al., 2023) as a LangGraph StateGraph.

    START -> retrieve -> grade_documents --sufficient--> formulate -> solve --ok--> verify --accepted--> answer -> END
                              ^    |                        ^           |  ^           |
                              |  insufficient               |         error |          rejected
                              |    v                        |           v  |           |
                          expand_retrieval                  |         refine           |
                                                            +--------------------------+

Task 8's linear LCEL chain becomes a graph with three loops:
  * retrieval loop   - the relevance judge keeps only useful clauses; if the kept rules call
                       predicates nothing in the context defines, retrieve again (max 2 rounds)
  * refinement loop  - solver errors go back to the LLM (Logic-LM self-refinement, max 3)
  * verify loop      - a self-check rejects goals that do not match the question and
                       sends the reason back to formulation (max 1)
"""

from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph

from logic_lm_lc.chain import default_llm
from logic_lm_lc.kb import DEFAULT_KB
from logic_lm_lc.retriever import build_retriever

from .nodes import Nodes
from .state import GraphState, Options

RECURSION_LIMIT = 60


def build_graph(llm=None, kb_path=DEFAULT_KB, embeddings=None, options=None, retriever=None,
                **flags):
    """Compile the graph. `flags` are Options fields, e.g. build_graph(llm, cot=False).
    `retriever` (question -> list[Document]) replaces the vector store, for tests."""
    opts = options or Options(**flags)
    retriever = retriever or build_retriever(kb_path, embeddings, opts.k)
    nodes = Nodes(llm or default_llm(), retriever, kb_path, opts)

    g = StateGraph(GraphState)
    for name in ["retrieve", "grade_documents", "expand_retrieval", "formulate",
                 "solve", "refine", "verify", "answer"]:
        g.add_node(name, getattr(nodes, name))

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade_documents")
    g.add_conditional_edges("grade_documents", nodes.route_after_grade,
                            ["formulate", "expand_retrieval"])
    g.add_edge("expand_retrieval", "grade_documents")
    g.add_edge("formulate", "solve")
    g.add_conditional_edges("solve", nodes.route_after_solve, ["refine", "verify", "answer"])
    g.add_edge("refine", "solve")
    g.add_conditional_edges("verify", nodes.route_after_verify, ["formulate", "answer"])
    g.add_edge("answer", END)
    return g.compile()


def build_chain(llm=None, kb_path=DEFAULT_KB, embeddings=None, options=None, retriever=None,
                **flags):
    """Same interface as Task 8's build_chain: question (str) -> GraphResult."""
    graph = build_graph(llm, kb_path, embeddings, options, retriever, **flags)
    return (RunnableLambda(lambda q: {"question": q})
            | graph.with_config(recursion_limit=RECURSION_LIMIT)
            | RunnableLambda(lambda state: state["result"]))


def mermaid(**kw):
    """Mermaid source of the compiled graph (needs no LLM calls)."""
    from langchain_core.embeddings import DeterministicFakeEmbedding
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    graph = build_graph(FakeListChatModel(responses=["x"]),
                        embeddings=DeterministicFakeEmbedding(size=8), **kw)
    return graph.get_graph().draw_mermaid()
