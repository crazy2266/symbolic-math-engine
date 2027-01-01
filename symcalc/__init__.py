"""symcalc: a small, dependency-free symbolic math engine built on a custom AST."""

from __future__ import annotations

from .ast import (
    Add,
    Constant,
    Div,
    Expr,
    Func,
    Mul,
    Neg,
    Number,
    Pow,
    Sub,
    Symbol,
    free_symbols,
)
from .calculus import diff, differentiate
from .errors import (
    DifferentiationError,
    DomainError,
    EvaluationError,
    IntegrationError,
    LexError,
    NumericalIntegrationError,
    ParseError,
    SymCalcError,
)
from .eval import bind, evaluate
from .integration import integrate
from .numeric import QuadratureResult, adaptive_simpson, integrate_definite, quadrature
from .parser import parse
from .printer import to_string
from .simplify import expand, simplify
from .substitute import substitute

__version__ = "0.1.0"

__all__ = [
    "Add",
    "Constant",
    "DifferentiationError",
    "Div",
    "DomainError",
    "EvaluationError",
    "Expr",
    "Func",
    "IntegrationError",
    "LexError",
    "Mul",
    "Neg",
    "Number",
    "NumericalIntegrationError",
    "ParseError",
    "Pow",
    "QuadratureResult",
    "Sub",
    "SymCalcError",
    "Symbol",
    "adaptive_simpson",
    "bind",
    "diff",
    "differentiate",
    "evaluate",
    "expand",
    "free_symbols",
    "integrate",
    "integrate_definite",
    "parse",
    "quadrature",
    "simplify",
    "substitute",
    "to_string",
]
