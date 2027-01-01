"""Symbolic differentiation on the expression AST."""

from __future__ import annotations

from fractions import Fraction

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
    depends_on,
    validate_expr,
    var_name,
)
from .errors import DifferentiationError
from .simplify import simplify

_ZERO = Number(0)
_ONE = Number(1)


def _diff(expr: Expr, var: str) -> Expr:
    if not depends_on(expr, var):
        return _ZERO
    if isinstance(expr, Symbol):
        return _ONE
    if isinstance(expr, Neg):
        return simplify(Neg(_diff(expr.operand, var)))
    if isinstance(expr, Add):
        return simplify(Add(_diff(expr.left, var), _diff(expr.right, var)))
    if isinstance(expr, Sub):
        return simplify(Sub(_diff(expr.left, var), _diff(expr.right, var)))
    if isinstance(expr, Mul):
        left, right = expr.left, expr.right
        return simplify(
            Add(
                Mul(_diff(left, var), right),
                Mul(left, _diff(right, var)),
            )
        )
    if isinstance(expr, Div):
        numerator, denominator = expr.numerator, expr.denominator
        quotient_rule = Div(
            Sub(
                Mul(_diff(numerator, var), denominator),
                Mul(numerator, _diff(denominator, var)),
            ),
            Pow(denominator, Number(2)),
        )
        return simplify(quotient_rule)
    if isinstance(expr, Pow):
        base, exponent = expr.base, expr.exponent
        base_depends = depends_on(base, var)
        exponent_depends = depends_on(exponent, var)
        if not exponent_depends:
            base_derivative = _diff(base, var)
            new_exponent = simplify(Sub(exponent, _ONE))
            return simplify(Mul(Mul(exponent, Pow(base, new_exponent)), base_derivative))
        if isinstance(base, Number) and base.value <= 0:
            raise DifferentiationError(
                f"Cannot differentiate ({base.value})^u with respect to {var} over the reals: "
                "the constant base is not positive"
            )
        exponent_derivative = _diff(exponent, var)
        log_base = simplify(Func("ln", base))
        if not base_depends:
            return simplify(Mul(Mul(Pow(base, exponent), log_base), exponent_derivative))
        base_derivative = _diff(base, var)
        logarithmic = simplify(
            Add(
                Mul(exponent_derivative, log_base),
                Mul(exponent, Div(base_derivative, base)),
            )
        )
        return simplify(Mul(Pow(base, exponent), logarithmic))
    if isinstance(expr, Func):
        name = expr.name
        argument = expr.arg
        argument_derivative = _diff(argument, var)
        if name == "log":
            name = "ln"
        argument_squared = Pow(argument, Number(2))
        if name == "sin":
            outer = Func("cos", argument)
        elif name == "cos":
            outer = Mul(Number(-1), Func("sin", argument))
        elif name == "tan":
            outer = Pow(Func("cos", argument), Number(-2))
        elif name == "asin":
            outer = Pow(Sub(_ONE, argument_squared), Number(Fraction(-1, 2)))
        elif name == "acos":
            outer = Mul(Number(-1), Pow(Sub(_ONE, argument_squared), Number(Fraction(-1, 2))))
        elif name == "atan":
            outer = Pow(Add(_ONE, argument_squared), Number(-1))
        elif name == "sinh":
            outer = Func("cosh", argument)
        elif name == "cosh":
            outer = Func("sinh", argument)
        elif name == "tanh":
            outer = Pow(Func("cosh", argument), Number(-2))
        elif name == "exp":
            outer = Func("exp", argument)
        elif name == "ln":
            outer = Pow(argument, Number(-1))
        elif name == "sqrt":
            outer = Mul(Number(Fraction(1, 2)), Pow(argument, Number(Fraction(-1, 2))))
        elif name == "abs":
            outer = Div(Func("abs", argument), argument)
        else:
            raise DifferentiationError(f"Unsupported function for differentiation: {name}")
        return simplify(Mul(outer, argument_derivative))
    raise DifferentiationError(f"Unsupported expression node for differentiation: {type(expr).__name__}")


def differentiate(expr: Expr, var: str | Symbol = "x", order: int = 1) -> Expr:
    """Differentiate ``expr`` with respect to ``var``, ``order`` times.

    Returns a simplified AST.  Raises ``DifferentiationError`` when a rule
    cannot be applied soundly over the reals.
    """
    validate_expr(expr)
    name = var_name(var)
    if isinstance(order, bool) or not isinstance(order, int):
        raise TypeError("Derivative order must be an integer")
    if order < 0:
        raise ValueError("Derivative order must be non-negative")
    current = simplify(expr)
    for _ in range(order):
        current = simplify(_diff(current, name))
    return current


diff = differentiate
