"""Terms, substitutions, unification and a parser for Prolog-style FOL clauses.

A first-order term is one of:
  * Var       a logic variable, e.g. X, Who, _
  * Struct    a constant (arity 0, e.g. bart) or a compound term (e.g. s(s(zero)))

Atomic sentences (predicates applied to terms) use the same Struct class, so
parent(homer, bart) is Struct('parent', (bart, homer)).
"""

import re
from dataclasses import dataclass


# ---------------------------------------------------------------- terms

class Var:
    """A logic variable. `id` is bumped every time a clause is renamed apart."""

    __slots__ = ("name", "id")

    def __init__(self, name, id=0):
        self.name = name
        self.id = id

    def __eq__(self, other):
        return isinstance(other, Var) and self.name == other.name and self.id == other.id

    def __hash__(self):
        return hash((self.name, self.id))

    def __repr__(self):
        return self.name if self.id == 0 else f"{self.name}_{self.id}"


class Struct:
    """A constant (no args) or compound term / atomic sentence f(t1, ..., tn)."""

    __slots__ = ("functor", "args")

    def __init__(self, functor, args=()):
        self.functor = functor
        self.args = tuple(args)

    @property
    def key(self):
        """Predicate indicator, e.g. ('parent', 2)."""
        return (self.functor, len(self.args))

    def __eq__(self, other):
        return (isinstance(other, Struct) and self.functor == other.functor
                and self.args == other.args)

    def __hash__(self):
        return hash((self.functor, self.args))

    def __repr__(self):
        # Printed the way SWI-Prolog's write/1 prints, so answers can be compared.
        if self.functor == "." and len(self.args) == 2:
            return _list_repr(self)
        if not self.args:
            return "[]" if self.functor == "[]" else self.functor
        if self.functor in INFIX and len(self.args) == 2:
            return f"{self.args[0]!r}{self.functor}{self.args[1]!r}"
        if self.functor == "\\+":
            return f"\\+{self.args[0]!r}"
        return f"{self.functor}({','.join(repr(a) for a in self.args)})"


INFIX = {"=", "\\="}
NIL = Struct("[]")


def _list_repr(t):
    items = []
    while isinstance(t, Struct) and t.functor == "." and len(t.args) == 2:
        items.append(repr(t.args[0]))
        t = t.args[1]
    tail = "" if t == NIL else f"|{t!r}"
    return f"[{','.join(items)}{tail}]"


def make_list(items, tail=NIL):
    for item in reversed(items):
        tail = Struct(".", (item, tail))
    return tail


@dataclass(frozen=True)
class Clause:
    """A definite clause  head :- body1, ..., bodyn.  A fact has an empty body."""

    head: Struct
    body: tuple = ()

    def __repr__(self):
        if not self.body:
            return f"{self.head!r}."
        return f"{self.head!r} :- {', '.join(repr(b) for b in self.body)}."


# ---------------------------------------------------------------- substitutions

def walk(t, s):
    """Follow variable bindings in substitution s until reaching a non-bound term."""
    while isinstance(t, Var) and t in s:
        t = s[t]
    return t


def substitute(t, s):
    """Apply substitution s to term t everywhere (SUBST in AIMA)."""
    t = walk(t, s)
    if isinstance(t, Struct) and t.args:
        return Struct(t.functor, (substitute(a, s) for a in t.args))
    return t


def term_vars(t, acc=None):
    """Variables of t in left-to-right first-occurrence order."""
    if acc is None:
        acc = []
    if isinstance(t, Var):
        if t not in acc:
            acc.append(t)
    else:
        for a in t.args:
            term_vars(a, acc)
    return acc


def is_ground(t):
    return not term_vars(t)


# ---------------------------------------------------------------- unification

def occurs(v, t, s):
    t = walk(t, s)
    if t == v:
        return True
    return isinstance(t, Struct) and any(occurs(v, a, s) for a in t.args)


def unify(x, y, s, occurs_check=True):
    """Return a substitution extending s that makes x and y identical, or None.

    s is never mutated (each binding makes a new dict), so the caller can keep
    the old substitution for backtracking.
    """
    x, y = walk(x, s), walk(y, s)
    if x == y:
        return s
    if isinstance(x, Var):
        return _bind(x, y, s, occurs_check)
    if isinstance(y, Var):
        return _bind(y, x, s, occurs_check)
    if x.functor != y.functor or len(x.args) != len(y.args):
        return None
    for a, b in zip(x.args, y.args):
        s = unify(a, b, s, occurs_check)
        if s is None:
            return None
    return s


def _bind(v, t, s, occurs_check):
    if occurs_check and occurs(v, t, s):
        return None  # X = f(X) has no finite solution
    s2 = dict(s)
    s2[v] = t
    return s2


# ---------------------------------------------------------------- parser

class ParseError(Exception):
    pass


_TOKEN = re.compile(r"""
    (?P<ws>\s+|%[^\n]*)
  | (?P<neck>:-)
  | (?P<op>\\\+|\\=|=)
  | (?P<var>[A-Z_][A-Za-z0-9_]*)
  | (?P<atom>[a-z][A-Za-z0-9_]*|\d+|'[^']*')
  | (?P<punct>[(),\[\]|.])
""", re.VERBOSE)


def _tokenize(text):
    pos, out = 0, []
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise ParseError(f"unexpected character {text[pos]!r} at offset {pos}")
        pos = m.end()
        if m.lastgroup != "ws":
            out.append((m.lastgroup, m.group()))
    out.append(("eof", ""))
    return out


class _Parser:
    def __init__(self, text):
        self.toks = _tokenize(text)
        self.i = 0
        self.vars = {}

    def peek(self):
        return self.toks[self.i]

    def take(self, value=None):
        kind, val = self.toks[self.i]
        if value is not None and val != value:
            raise ParseError(f"expected {value!r} but found {val or 'end of input'!r}")
        self.i += 1
        return kind, val

    # term := var | atom [ '(' term {',' term} ')' ] | list
    def term(self):
        kind, val = self.peek()
        if kind == "var":
            self.take()
            if val == "_":
                return Var(f"_G{len(self.vars)}_{self.i}")  # each _ is a fresh variable
            return self.vars.setdefault(val, Var(val))
        if kind == "atom":
            self.take()
            name = val.strip("'")
            if self.peek()[1] == "(":
                self.take("(")
                args = [self.term()]
                while self.peek()[1] == ",":
                    self.take(",")
                    args.append(self.term())
                self.take(")")
                return Struct(name, args)
            return Struct(name)
        if val == "[":
            return self.list_term()
        raise ParseError(f"expected a term but found {val or 'end of input'!r}")

    def list_term(self):
        self.take("[")
        if self.peek()[1] == "]":
            self.take("]")
            return NIL
        items = [self.term()]
        while self.peek()[1] == ",":
            self.take(",")
            items.append(self.term())
        tail = NIL
        if self.peek()[1] == "|":
            self.take("|")
            tail = self.term()
        self.take("]")
        return make_list(items, tail)

    # goal := '\+' goal | term [ ('=' | '\=') term ]
    def goal(self):
        if self.peek()[1] == "\\+":
            self.take()
            return Struct("\\+", (self.goal(),))
        left = self.term()
        if self.peek()[1] in INFIX:
            _, op = self.take()
            return Struct(op, (left, self.term()))
        if isinstance(left, Var):
            raise ParseError("a goal cannot be a bare variable")
        return left

    def goals(self):
        out = [self.goal()]
        while self.peek()[1] == ",":
            self.take(",")
            out.append(self.goal())
        return tuple(out)

    def clause(self):
        self.vars = {}
        head = self.goal()
        body = ()
        if self.peek()[0] == "neck":
            self.take()
            body = self.goals()
        self.take(".")
        return Clause(head, body)


def parse_program(text):
    """Parse a whole knowledge base: a sequence of clauses ending in '.'."""
    p = _Parser(text)
    clauses = []
    while p.peek()[0] != "eof":
        clauses.append(p.clause())
    return clauses


def parse_query(text):
    """Parse a conjunctive query such as 'grandparent(X, bart), \\+ parent(X, lisa)'.

    Returns (goals, named_vars) where named_vars maps each variable name the
    user typed (except _) to its Var, in order of first appearance.
    """
    text = text.strip()
    if text.endswith("."):
        text = text[:-1]
    p = _Parser(text)
    goals = p.goals()
    if p.peek()[0] != "eof":
        raise ParseError(f"unexpected {p.peek()[1]!r} after query")
    return goals, dict(p.vars)


def parse_term(text):
    p = _Parser(text)
    t = p.term()
    p.take("")
    return t
