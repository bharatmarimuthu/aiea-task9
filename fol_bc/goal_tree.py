"""Build the AND/OR goal tree for a hypothesis without looking at any facts.

This is the generalised version of UCSC CSE 240 Assignment 4, problem 6
(backchain_to_goal_tree). Each goal becomes OR(goal itself, AND(body of rule 1),
AND(body of rule 2), ...), expanded recursively, then flattened: a one-child
AND/OR collapses to its child, and an OR inside an OR (AND inside an AND) is
merged into its parent.
"""

from .logic import Var, substitute, term_vars, unify


class AND(tuple):
    def __repr__(self):
        return "AND(" + ", ".join(repr(c) for c in self) + ")"


class OR(tuple):
    def __repr__(self):
        return "OR(" + ", ".join(repr(c) for c in self) + ")"


def goal_tree(kb, goal, _ancestors=()):
    from .logic import parse_query
    if isinstance(goal, str):
        (goal,), _ = parse_query(goal)
    # Stop on a goal that repeats an ancestor up to variable renaming, so
    # recursive rules such as ancestor/2 give a finite tree.
    key = _variant_key(goal)
    if key in _ancestors:
        return goal
    branches = [goal]
    for clause in kb.clauses.get(goal.key, ()):
        if not clause.body:
            continue  # facts are what the leaves get tested against, not rules to expand
        head, body = kb._rename(clause)
        s = unify(head, goal, {})
        if s is None:
            continue
        branches.append(AND(goal_tree(kb, substitute(b, s), _ancestors + (key,))
                            for b in body))
    return simplify(OR(branches))


def _variant_key(goal):
    """Rename variables to V0, V1, ... in order, so p(X_3, b) and p(Y_9, b) match."""
    mapping = {v: Var(f"V{i}") for i, v in enumerate(term_vars(goal))}
    return substitute(goal, mapping)


def simplify(node):
    if not isinstance(node, (AND, OR)):
        return node
    kind = type(node)
    flat = []
    for child in map(simplify, node):
        for c in (child if type(child) is kind else (child,)):
            if c not in flat:
                flat.append(c)
    return flat[0] if len(flat) == 1 else kind(flat)


def pretty(node, indent=0):
    pad = "  " * indent
    if not isinstance(node, (AND, OR)):
        return f"{pad}{node!r}"
    inner = ",\n".join(pretty(c, indent + 1) for c in node)
    return f"{pad}{type(node).__name__}(\n{inner})"
