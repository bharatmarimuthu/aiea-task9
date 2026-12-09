"""Backward chaining (SLD resolution) over first-order definite clauses.

This follows FOL-BC-ASK from Russell & Norvig (AIMA 4e, Fig. 9.6):

    FOL-BC-OR(goal, theta):   for each clause whose head unifies with goal,
                              rename it apart, unify, then prove its body
    FOL-BC-AND(goals, theta): prove the first goal, then the rest under each
                              answer of the first (backtracking via generators)

Both are Python generators, so answers come out lazily, one at a time, in the
same order Prolog would give them (clauses top to bottom, goals left to right).
Each answer also carries a proof tree recording which clause proved each goal.
"""

import sys
from dataclasses import dataclass, field

from .logic import (Clause, Struct, Var, parse_program, parse_query, substitute,
                    term_vars, unify)

sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))

BUILTINS = {("true", 0), ("=", 2), ("\\=", 2), ("\\+", 1)}


class DepthLimitExceeded(RuntimeError):
    """Raised when a proof branch gets deeper than KB.max_depth.

    Plain depth-first backward chaining is incomplete: a left-recursive rule
    such as  p(X, Z) :- p(X, Y), p(Y, Z).  makes it recurse forever. We raise
    instead of silently cutting the branch so the caller knows answers may be
    missing.
    """


@dataclass
class Proof:
    """One node of a proof tree: `goal` was proved using `how`."""

    goal: Struct
    how: object           # a Clause, or a string such as "builtin" / "negation as failure"
    children: tuple = ()

    def render(self, s, indent=0):
        pad = "  " * indent
        g = substitute(self.goal, s)
        if isinstance(self.how, Clause) and not self.how.body:
            line = f"{pad}{g!r}   [fact]"
        elif isinstance(self.how, Clause):
            line = f"{pad}{g!r}   [rule: {self.how!r}]"
        else:
            line = f"{pad}{g!r}   [{self.how}]"
        return "\n".join([line] + [c.render(s, indent + 1) for c in self.children])


@dataclass
class Stats:
    calls: int = 0        # goals attempted
    unifications: int = 0  # head unifications tried
    max_depth: int = 0


@dataclass
class Answer:
    bindings: dict        # variable name -> term
    proofs: tuple         # one Proof per query goal
    subst: dict = field(repr=False, default_factory=dict)

    def explain(self):
        return "\n".join(p.render(self.subst) for p in self.proofs)

    def __repr__(self):
        if not self.bindings:
            return "true"
        return ", ".join(f"{k} = {v!r}" for k, v in self.bindings.items())


class KB:
    """A first-order knowledge base of definite clauses, queried by backward chaining."""

    def __init__(self, text="", max_depth=500, occurs_check=True, trace=False):
        self.clauses = {}            # predicate key -> [Clause], in program order
        self.max_depth = max_depth
        self.occurs_check = occurs_check
        self.trace = trace
        self.stats = Stats()
        self._fresh = 0
        if text:
            self.tell(text)

    # ------------------------------------------------------------ TELL

    def tell(self, text):
        for clause in parse_program(text):
            self.add(clause)
        return self

    def add(self, clause):
        if clause.head.key in BUILTINS:
            raise ValueError(f"cannot redefine built-in {clause.head.key}")
        self.clauses.setdefault(clause.head.key, []).append(clause)

    @classmethod
    def from_file(cls, path, **kw):
        with open(path) as f:
            return cls(f.read(), **kw)

    def all_clauses(self):
        return [c for cs in self.clauses.values() for c in cs]

    # ------------------------------------------------------------ ASK

    def ask(self, query, limit=None):
        """Yield an Answer for every proof of `query` (a string), lazily."""
        goals, named = parse_query(query) if isinstance(query, str) else (tuple(query), {})
        self.stats = Stats()
        count = 0
        for s, proofs in self._solve_all(goals, {}, 0):
            yield Answer({name: substitute(v, s) for name, v in named.items()}, proofs, s)
            count += 1
            if limit is not None and count >= limit:
                return

    def ask_all(self, query, limit=None):
        return list(self.ask(query, limit))

    def prove(self, query):
        """True if the query has at least one proof."""
        return next(self.ask(query), None) is not None

    # ------------------------------------------------------------ the chainer

    def _rename(self, clause):
        """Standardize apart: give the clause's variables fresh ids."""
        self._fresh += 1
        mapping = {v: Var(v.name, self._fresh)
                   for v in term_vars(Struct("$", (clause.head, *clause.body)))}
        return (substitute(clause.head, mapping),
                tuple(substitute(b, mapping) for b in clause.body))

    def _solve_all(self, goals, s, depth):
        """FOL-BC-AND: yield (substitution, proofs) for every way to prove all goals."""
        if not goals:
            yield s, ()
            return
        first, rest = goals[0], goals[1:]
        for s1, p1 in self._solve(first, s, depth):
            for s2, p_rest in self._solve_all(rest, s1, depth):
                yield s2, (p1,) + p_rest

    def _solve(self, goal, s, depth):
        """FOL-BC-OR with Prolog-style CALL/EXIT/FAIL tracing around it."""
        if self.trace:
            print(f"{'  ' * depth}CALL {substitute(goal, s)!r}")
        found = False
        for s1, proof in self._solve_goal(goal, s, depth):
            found = True
            if self.trace:
                print(f"{'  ' * depth}EXIT {substitute(goal, s1)!r}")
            yield s1, proof
        if self.trace:
            print(f"{'  ' * depth}{'DONE' if found else 'FAIL'} {substitute(goal, s)!r}")

    def _solve_goal(self, goal, s, depth):
        self.stats.calls += 1
        self.stats.max_depth = max(self.stats.max_depth, depth)
        if depth > self.max_depth:
            raise DepthLimitExceeded(
                f"proof depth passed {self.max_depth} while proving {substitute(goal, s)!r}")
        g = substitute(goal, s)
        if isinstance(g, Var):
            raise TypeError("cannot call an unbound variable as a goal")

        # built-ins (not part of pure FOL, but standard in logic programming)
        if g.key == ("true", 0):
            yield s, Proof(goal, "builtin")
            return
        if g.key == ("=", 2):
            s1 = unify(g.args[0], g.args[1], s, self.occurs_check)
            if s1 is not None:
                yield s1, Proof(goal, "builtin unify")
            return
        if g.key == ("\\=", 2):
            if unify(g.args[0], g.args[1], s, self.occurs_check) is None:
                yield s, Proof(goal, "builtin not-unifiable")
            return
        if g.key == ("\\+", 1):
            # Negation as failure: succeed iff the inner goal has no proof.
            # Like Prolog, this is only sound when the inner goal is ground.
            if next(self._solve(g.args[0], s, depth + 1), None) is None:
                yield s, Proof(goal, "negation as failure: no proof found")
            return

        for clause in self.clauses.get(g.key, ()):
            head, body = self._rename(clause)
            self.stats.unifications += 1
            s1 = unify(head, g, s, self.occurs_check)
            if s1 is None:
                continue
            for s2, kids in self._solve_all(body, s1, depth + 1):
                yield s2, Proof(goal, clause, kids)
