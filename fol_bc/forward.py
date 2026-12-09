"""A forward chainer for function-free (Datalog) knowledge bases.

It is here to cross-check the backward chainer: on a function-free KB, the
set of ground atoms that forward chaining derives must equal the set of
answers backward chaining finds. It also shows the trade-off from the
readings: forward chaining derives *everything* (data-driven), backward
chaining only what the query needs (goal-driven).

Negation (\\+) is handled by stratification, as in Datalog: predicates are
split into layers so a negated predicate is fully computed before any rule
that negates it runs.
"""

from dataclasses import dataclass

from .logic import Struct, is_ground, substitute, unify


class NotStratifiable(ValueError):
    pass


@dataclass
class FCResult:
    facts: set
    rounds: int
    rule_firings: int

    def query(self, functor, arity):
        return {f for f in self.facts if f.key == (functor, arity)}


def _body_preds(body):
    for g in body:
        if g.key == ("\\+", 1):
            yield g.args[0].key, True
        elif g.key not in {("=", 2), ("\\=", 2), ("true", 0)}:
            yield g.key, False


def stratify(clauses):
    """Assign each predicate a stratum: >= its positive deps, > its negative deps."""
    preds = {c.head.key for c in clauses}
    stratum = {p: 0 for p in preds}
    for _ in range(len(preds) + 1):
        changed = False
        for c in clauses:
            for dep, negated in _body_preds(c.body):
                need = stratum.get(dep, 0) + (1 if negated else 0)
                if stratum[c.head.key] < need:
                    stratum[c.head.key] = need
                    changed = True
        if not changed:
            return stratum
    raise NotStratifiable("negation through recursion: no stratification exists")


def forward_chain(kb):
    """Naive bottom-up evaluation to a fixpoint, one stratum at a time."""
    clauses = kb.all_clauses()
    stratum = stratify(clauses)
    facts = set()
    index = {}       # predicate key -> set of facts, for joins

    def add(f):
        if f not in facts:
            facts.add(f)
            index.setdefault(f.key, set()).add(f)
            return True
        return False

    rounds = firings = 0
    for level in sorted(set(stratum.values())):
        rules = [c for c in clauses if stratum[c.head.key] == level]
        changed = True
        while changed:
            rounds += 1
            changed = False
            new = []
            for c in rules:
                for s in _match(c.body, {}, index):
                    head = substitute(c.head, s)
                    if not is_ground(head):
                        raise ValueError(f"unsafe rule (head not ground): {c!r}")
                    if head.args and any(a.args for a in head.args):
                        raise ValueError("forward chaining here is Datalog-only "
                                         f"(no function symbols): {c!r}")
                    firings += 1
                    new.append(head)
            for f in new:
                changed |= add(f)
    return FCResult(facts, rounds, firings)


def _match(body, s, index):
    """Yield substitutions that satisfy every body goal against the current facts."""
    if not body:
        yield s
        return
    g, rest = body[0], body[1:]
    key = g.key
    if key == ("true", 0):
        yield from _match(rest, s, index)
    elif key == ("=", 2):
        s1 = unify(g.args[0], g.args[1], s)
        if s1 is not None:
            yield from _match(rest, s1, index)
    elif key == ("\\=", 2):
        a, b = substitute(g.args[0], s), substitute(g.args[1], s)
        if not (is_ground(a) and is_ground(b)):
            raise ValueError(f"unsafe rule: {g!r} reached with unbound variables")
        if a != b:
            yield from _match(rest, s, index)
    elif key == ("\\+", 1):
        inner = substitute(g.args[0], s)
        if not is_ground(inner):
            raise ValueError(f"unsafe negation: {inner!r} is not ground")
        if inner not in index.get(inner.key, ()):
            yield from _match(rest, s, index)
    else:
        for f in list(index.get(key, ())):
            s1 = unify(g, f, s)
            if s1 is not None:
                yield from _match(rest, s1, index)
