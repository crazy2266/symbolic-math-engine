"""Structural substitution on expression trees."""

from __future__ import annotations

from .ast import (
    Add,
    Div,
    Expr,
    Func,
    Mul,
    Neg,
    Pow,
    Sub,
    validate_expr,
)


def substitute(expr: Expr, target: Expr, replacement: Expr) -> Expr:
    """Replace every subtree structurally equal to ``target`` with ``replacement``."""
    validate_expr(expr)
    validate_expr(target)
    validate_expr(replacement)
    if expr == target:
        return replacement
    if isinstance(expr, Neg):
        return Neg(substitute(expr.operand, target, replacement))
    if isinstance(expr, Add):
        return Add(
            substitute(expr.left, target, replacement),
            substitute(expr.right, target, replacement),
        )
    if isinstance(expr, Sub):
        return Sub(
            substitute(expr.left, target, replacement),
            substitute(expr.right, target, replacement),
        )
    if isinstance(expr, Mul):
        return Mul(
            substitute(expr.left, target, replacement),
            substitute(expr.right, target, replacement),
        )
    if isinstance(expr, Div):
        return Div(
            substitute(expr.numerator, target, replacement),
            substitute(expr.denominator, target, replacement),
        )
    if isinstance(expr, Pow):
        return Pow(
            substitute(expr.base, target, replacement),
            substitute(expr.exponent, target, replacement),
        )
    if isinstance(expr, Func):
        return Func(expr.name, substitute(expr.arg, target, replacement))
    return expr
