"""RAG over the knowledge base: embed each clause, retrieve the top k for a question."""

from langchain_core.runnables import RunnableLambda
from langchain_core.vectorstores import InMemoryVectorStore

from .kb import DEFAULT_KB, kb_documents, kb_text

EMBED_MODEL = "nomic-embed-text"


def default_embeddings(model=EMBED_MODEL):
    from langchain_ollama import OllamaEmbeddings
    return OllamaEmbeddings(model=model)


def build_retriever(kb_path=DEFAULT_KB, embeddings=None, k=8):
    """An InMemoryVectorStore retriever over the KB's clauses."""
    store = InMemoryVectorStore.from_documents(
        kb_documents(kb_path), embeddings or default_embeddings())
    return store.as_retriever(search_kwargs={"k": k})


def format_docs(docs):
    # keep file order so facts and rules read naturally
    docs = sorted(docs, key=lambda d: d.metadata.get("line", 0))
    return "\n".join(d.page_content for d in docs)


def context_runnable(mode="rag", kb_path=DEFAULT_KB, embeddings=None, k=8):
    """question -> context string.

    rag  : top-k retrieved clauses (the Task 8 RAG step)
    full : the whole KB (ablation: no retrieval)
    none : no clauses, only the predicate list in the prompt (ablation)
    """
    if mode == "rag":
        return build_retriever(kb_path, embeddings, k) | RunnableLambda(format_docs)
    if mode == "full":
        text = kb_text(kb_path)
        return RunnableLambda(lambda _q: text)
    if mode == "none":
        return RunnableLambda(lambda _q: "(none)")
    raise ValueError(f"unknown context mode {mode!r}")
