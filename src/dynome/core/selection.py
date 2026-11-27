"""An MDTraj-style atom selection language, evaluated on Topology arrays.

Examples: ``"protein and name CA"``, ``"resid 0 to 9"``, ``"resname ALA GLY"``,
``"not water and element != H"``, ``"name =~ 'C.*'"``, ``"resSeq in [3, 5]"``.
"""
from __future__ import annotations

import re
import numpy as np

from .topology import ONE_LETTER

_TOKEN = re.compile(r"""
    \s*(?:
      (?P<op>==|!=|<=|>=|=~|&&|\|\||[<>!()\[\],])
    | '(?P<sq>[^']*)'
    | "(?P<dq>[^"]*)"
    | (?P<word>[^\s()\[\],<>=!&|'"]+)
    )""", re.X)

_BOOL = {"and": "and", "&&": "and", "or": "or", "||": "or", "not": "not", "!": "not"}
_FLAGS = {
    "all": "all", "everything": "all", "none": "none", "nothing": "none",
    "protein": "is_protein", "is_protein": "is_protein",
    "water": "is_water", "waters": "is_water", "is_water": "is_water",
    "nucleic": "is_nucleic", "is_nucleic": "is_nucleic",
    "backbone": "is_backbone", "is_backbone": "is_backbone",
    "sidechain": "is_sidechain", "is_sidechain": "is_sidechain",
}
_FIELDS = {
    "index": "index", "name": "name", "element": "element", "symbol": "element", "type": "element",
    "mass": "mass", "resname": "resname", "resn": "resname", "resid": "resid", "resi": "resid",
    "residue": "resseq", "resseq": "resseq", "chainid": "chainid", "n_bonds": "n_bonds",
    "rescode": "rescode", "code": "rescode", "resc": "rescode",
}
_STRING_FIELDS = {"name", "element", "resname", "rescode"}


class SelectionError(ValueError):
    pass


def _tokenize(text: str):
    tokens, pos = [], 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise SelectionError(f"cannot parse selection at: {text[pos:]!r}")
        pos = m.end()
        if m.group("op"):
            tokens.append(("op", m.group("op")))
        elif m.group("sq") is not None:
            tokens.append(("str", m.group("sq")))
        elif m.group("dq") is not None:
            tokens.append(("str", m.group("dq")))
        else:
            tokens.append(("word", m.group("word")))
    return tokens


class _Parser:
    def __init__(self, top, text):
        self.top, self.tokens, self.i = top, _tokenize(text), 0
        self.n = top.n_atoms

    # -- token helpers
    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else (None, None)

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def _is_bool(self, kind, val, which=None):
        if kind not in ("op", "word") or val is None:
            return False
        b = _BOOL.get(val.lower() if kind == "word" else val)
        return b is not None and (which is None or b == which)

    # -- grammar
    def parse(self):
        if not self.tokens:
            raise SelectionError("empty selection")
        mask = self.or_expr()
        if self.i != len(self.tokens):
            raise SelectionError(f"unexpected token {self.peek()[1]!r}")
        return mask

    def or_expr(self):
        mask = self.and_expr()
        while self._is_bool(*self.peek(), which="or"):
            self.take()
            mask = mask | self.and_expr()
        return mask

    def and_expr(self):
        mask = self.not_expr()
        while self._is_bool(*self.peek(), which="and"):
            self.take()
            mask = mask & self.not_expr()
        return mask

    def not_expr(self):
        if self._is_bool(*self.peek(), which="not"):
            self.take()
            return ~self.not_expr()
        return self.primary()

    def primary(self):
        kind, val = self.take()
        if kind is None:
            raise SelectionError("selection ended unexpectedly")
        if kind == "op" and val == "(":
            mask = self.or_expr()
            if self.take() != ("op", ")"):
                raise SelectionError("missing closing parenthesis")
            return mask
        if kind != "word":
            raise SelectionError(f"unexpected token {val!r}")
        low = val.lower()
        if low in _FLAGS:
            flag = _FLAGS[low]
            if flag == "all":
                return np.ones(self.n, dtype=bool)
            if flag == "none":
                return np.zeros(self.n, dtype=bool)
            return getattr(self.top, flag).copy()
        if low in _FIELDS:
            return self.condition(_FIELDS[low])
        raise SelectionError(f"unknown selection keyword {val!r}")

    # -- field conditions
    def _column(self, field):
        t = self.top
        return {
            "index": lambda: np.arange(self.n),
            "name": lambda: t.atom_names,
            "element": lambda: t.atom_elements,
            "mass": lambda: t.masses,
            "resname": lambda: t.atom_resnames,
            "resid": lambda: t.atom_residue,
            "resseq": lambda: t.residue_seqs[t.atom_residue],
            "chainid": lambda: t.atom_chain,
            "n_bonds": lambda: t.n_bonds_per_atom,
            "rescode": lambda: np.array(
                [ONE_LETTER.get(n, "") for n in t.residue_names], dtype=object)[t.atom_residue],
        }[field]()

    def _value(self, field, raw):
        if field in _STRING_FIELDS:
            return raw
        try:
            return float(raw) if field == "mass" else int(raw)
        except ValueError:
            raise SelectionError(f"{field} needs a number, got {raw!r}") from None

    def _is_value(self, kind, val):
        if kind == "str":
            return True
        return kind == "word" and not self._is_bool(kind, val) and val.lower() != "to"

    def condition(self, field):
        col = self._column(field)
        kind, val = self.peek()
        if kind == "op" and val in ("==", "!=", "<", "<=", ">", ">="):
            self.take()
            k, raw = self.take()
            if k not in ("word", "str"):
                raise SelectionError(f"missing value after {val}")
            v = self._value(field, raw)
            if field in _STRING_FIELDS and val not in ("==", "!="):
                raise SelectionError(f"{field} supports only == and !=")
            return {"==": col == v, "!=": col != v, "<": col < v, "<=": col <= v,
                    ">": col > v, ">=": col >= v}[val] if field not in _STRING_FIELDS else \
                (np.array(col == v, dtype=bool) if val == "==" else np.array(col != v, dtype=bool))
        if kind == "op" and val == "=~":
            self.take()
            k, raw = self.take()
            if k not in ("word", "str"):
                raise SelectionError("missing pattern after =~")
            pat = re.compile(raw)
            return np.array([pat.match(str(x)) is not None for x in col], dtype=bool)
        if kind == "word" and val.lower() == "in":
            self.take()
            if self.take() != ("op", "["):
                raise SelectionError("expected [ after in")
            values = []
            while True:
                k, raw = self.take()
                if (k, raw) == ("op", "]"):
                    break
                if (k, raw) == ("op", ","):
                    continue
                if k not in ("word", "str"):
                    raise SelectionError("unterminated list after in")
                values.append(self._value(field, raw))
            return np.isin(col, np.array(values, dtype=object if field in _STRING_FIELDS else None))
        # bare values: "name CA CB", "resid 1 to 10", "resid 1 3 5"
        mask = np.zeros(self.n, dtype=bool)
        seen = False
        while self._is_value(*self.peek()):
            _, raw = self.take()
            v = self._value(field, raw)
            k2, v2 = self.peek()
            if k2 == "word" and v2.lower() == "to":
                self.take()
                k3, raw3 = self.take()
                if k3 not in ("word", "str"):
                    raise SelectionError("missing upper bound after 'to'")
                hi = self._value(field, raw3)
                if field in _STRING_FIELDS:
                    raise SelectionError(f"{field} does not support ranges")
                mask |= (col >= v) & (col <= hi)
            else:
                mask |= np.array(col == v, dtype=bool)
            seen = True
        if not seen:
            raise SelectionError(f"missing value for {field}")
        return mask


def select(top, selection: str) -> np.ndarray:
    """Indices of atoms in ``top`` matching ``selection``; an empty array when nothing matches."""
    mask = _Parser(top, selection).parse()
    return np.flatnonzero(mask).astype(np.int64)
