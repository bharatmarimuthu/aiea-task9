"""Turn the Prolog knowledge base into LangChain Documents for retrieval.

Each clause becomes one Document. Its page_content is the clause plus a
plain-English gloss, so a question like "Is the plank a good home workout?"
can match the rule for home_workout/1 and the facts about the plank.
Rule glosses come from the "%% ..." comment above the rule in the .pl file;
fact glosses are generated from a template per predicate.
"""

from pathlib import Path

from langchain_core.documents import Document

from fol_bc.logic import parse_program

DEFAULT_KB = Path(__file__).resolve().parent.parent / "kb" / "gym.pl"

FACT_GLOSS = {
    ("requires_equipment", 2): "the {0} exercise requires {1} equipment",
    ("targets", 2): "the {0} exercise targets (works) the {1} muscle",
    ("member", 2): "list membership, base case",
}


def _words(term):
    return repr(term).replace("_", " ")


def kb_documents(path=DEFAULT_KB):
    """Return one Document per clause, in file order."""
    docs, gloss = [], None
    for lineno, raw in enumerate(Path(path).read_text().splitlines(), 1):
        line = raw.strip()
        if line.startswith("%%"):
            gloss = line.lstrip("%").strip()
            continue
        if not line or line.startswith("%"):
            continue
        (clause,) = parse_program(line)           # every clause sits on one line
        if clause.body:
            kind, text = "rule", gloss or ""
            gloss = None
        else:
            kind = "fact"
            template = FACT_GLOSS.get(clause.head.key, "")
            text = template.format(*(_words(a) for a in clause.head.args))
        content = f"{line}  % {text}" if text else line
        docs.append(Document(
            page_content=content,
            metadata={"kind": kind, "predicate": "%s/%d" % clause.head.key, "line": lineno},
        ))
    return docs


def kb_text(path=DEFAULT_KB):
    """All clauses with their glosses, one per line (the no-RAG context)."""
    return "\n".join(d.page_content for d in kb_documents(path))
