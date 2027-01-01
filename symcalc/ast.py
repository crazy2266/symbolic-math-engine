"""Immutable abstract syntax tree nodes for mathematical expressions.

The tree is the single source of truth for every operation in the engine.
Expressions are never compiled to Python source or passed to ``eval``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterator

CONSTANT_NAMES = ("pi", "e")
FUNCTION_NAMES = (
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "tanh",
    "exp",
    "ln",
    "log",
    "sqrt",
    "abs",
)
RESERVED_NAMES = frozenset(CONSTANT_NAMES + FUNCTION_NAMES)
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _coerce_fraction(value: object) -> Fraction:
    if isinstance(value, bool):
        raise TypeError("Number value cannot be a bool")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        return Fraction(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Number value must be finite")
        return Fraction(str(value))
    raise TypeError(f"Unsupported Number value type: {type(value).__name__}")


class Expr:
    """Base class for all expression nodes."""

    __slots__ = ()

    def children(self) -> tuple["Expr", ...]:
        return ()

    def walk(self) -> Iterator["Expr"]:
        yield self
        for child in self.children():
            yield from child.walk()

    def node_count(self) -> int:
        return sum(1 for _ in self.walk())


@dataclass(frozen=True, slots=True)
class Number(Expr):
    """Exact rational numeric literal."""

    value: Fraction

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _coerce_fraction(self.value))


@dataclass(frozen=True, slots=True)
class Constant(Expr):
    """Named mathematical constant (``pi`` or ``e``)."""

    name: str

    def __post_init__(self) -> None:
        if self.name not in CONSTANT_NAMES:
            raise ValueError(f"Unknown constant: {self.name!r}")


@dataclass(frozen=True, slots=True)
class Symbol(Expr):
    """Free variable, for example ``x``."""

    name: str

    def __post_init__(self) -> None:
        if not _IDENTIFIER_RE.match(self.name):
            raise ValueError(f"Invalid symbol name: {self.name!r}")
        if self.name in RESERVED_NAMES:
            raise ValueError(f"Reserved name cannot be used as a symbol: {self.name!r}")


@dataclass(frozen=True, slots=True)
class Neg(Expr):
    operand: Expr

    def children(self) -> tuple[Expr, ...]:
        return (self.operand,)


@dataclass(frozen=True, slots=True)
class Add(Expr):
    left: Expr
    right: Expr

    def children(self) -> tuple[Expr, ...]:
        return (self.left, self.right)


@dataclass(frozen=True, slots=True)
class Sub(Expr):
    left: Expr
    right: Expr

    def children(self) -> tuple[Expr, ...]:
        return (self.left, self.right)


@dataclass(frozen=True, slots=True)
class Mul(Expr):
    left: Expr
    right: Expr

    def children(self) -> tuple[Expr, ...]:
        return (self.left, self.right)


@dataclass(frozen=True, slots=True)
class Div(Expr):
    numerator: Expr
    denominator: Expr

    def children(self) -> tuple[Expr, ...]:
        return (self.numerator, self.denominator)


@dataclass(frozen=True, slots=True)
class Pow(Expr):
    base: Expr
    exponent: Expr

    def children(self) -> tuple[Expr, ...]:
        return (self.base, self.exponent)


@dataclass(frozen=True, slots=True)
class Func(Expr):
    """Unary function application such as ``sin(x)``."""

    name: str
    arg: Expr

    def __post_init__(self) -> None:
        if self.name not in FUNCTION_NAMES:
            raise ValueError(f"Unknown function: {self.name!r}")

    def children(self) -> tuple[Expr, ...]:
        return (self.arg,)


def free_symbols(expr: Expr) -> set[str]:
    """Return names of all symbols occurring in ``expr``."""
    return {node.name for node in expr.walk() if isinstance(node, Symbol)}


def depends_on(expr: Expr, var: str) -> bool:
    """Return True if ``expr`` contains the symbol named ``var``."""
    if isinstance(expr, Symbol):
        return expr.name == var
    return any(depends_on(child, var) for child in expr.children())


def validate_expr(expr: object) -> Expr:
    if not isinstance(expr, Expr):
        raise TypeError(f"Expected an Expr node, got {type(expr).__name__}")
    return expr


def var_name(var: str | Symbol) -> str:
    """Validate and return the name of a variable argument."""
    if isinstance(var, Symbol):
        return var.name
    if isinstance(var, str):
        Symbol(var)
        return var
    raise TypeError(f"Variable must be a name or Symbol, got {type(var).__name__}")
