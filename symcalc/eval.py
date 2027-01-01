"""Direct AST evaluation in IEEE-754 double precision."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Callable, Mapping

from .ast import (
    RESERVED_NAMES,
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
    validate_expr,
    var_name,
)
from .errors import DomainError, EvaluationError

_CONSTANT_VALUES = {"pi": math.pi, "e": math.e}


def _to_finite_float(value: object, label: str) -> float:
    if isinstance(value, bool) or isinstance(value, complex):
        raise EvaluationError(f"{label} must be a real number")
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise EvaluationError(f"{label} must be a real number") from exc
    if not math.isfinite(result):
        raise EvaluationError(f"{label} must be finite")
    return result


def _prepare_env(env: Mapping[str, object] | None) -> dict[str, float]:
    if env is None:
        return {}
    if not isinstance(env, Mapping):
        raise TypeError("env must be a mapping of variable names to numbers")
    prepared: dict[str, float] = {}
    for key, value in env.items():
        if not isinstance(key, str):
            raise EvaluationError("Variable names must be strings")
        if key in RESERVED_NAMES:
            raise EvaluationError(f"Cannot override reserved name '{key}'")
        prepared[key] = _to_finite_float(value, f"Value for variable '{key}'")
    return prepared


def _pow(base: float, exponent: float) -> float:
    if base == 0.0:
        if exponent == 0.0:
            return 1.0
        if exponent < 0.0:
            raise EvaluationError("Division by zero: zero raised to a negative power")
        return 0.0
    if base < 0.0:
        if not exponent.is_integer():
            raise DomainError(
                f"Negative base {base:g} with non-integer exponent {exponent:g} is not real-valued"
            )
        try:
            result = base**exponent
        except OverflowError as exc:
            raise EvaluationError("Numeric overflow in exponentiation") from exc
        if isinstance(result, complex):
            raise DomainError("Exponentiation produced a complex value")
        if not math.isfinite(result):
            raise EvaluationError("Exponentiation produced a non-finite result")
        return float(result)
    try:
        result = math.pow(base, exponent)
    except OverflowError as exc:
        raise EvaluationError("Numeric overflow in exponentiation") from exc
    except ValueError as exc:
        raise DomainError("Exponentiation is outside the real domain") from exc
    if not math.isfinite(result):
        raise EvaluationError("Exponentiation produced a non-finite result")
    return result


def _call_function(name: str, argument: float) -> float:
    if name == "log":
        name = "ln"
    if name == "abs":
        return abs(argument)
    unary = {
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "asin": math.asin,
        "acos": math.acos,
        "atan": math.atan,
        "sinh": math.sinh,
        "cosh": math.cosh,
        "tanh": math.tanh,
        "exp": math.exp,
        "ln": math.log,
        "sqrt": math.sqrt,
    }
    function = unary.get(name)
    if function is None:
        raise EvaluationError(f"Unknown function '{name}'")
    try:
        result = function(argument)
    except ValueError as exc:
        raise DomainError(f"{name}({argument:g}) is outside the real domain") from exc
    except OverflowError as exc:
        raise EvaluationError(f"Numeric overflow in {name}({argument:g})") from exc
    if not math.isfinite(result):
        raise EvaluationError(f"{name}({argument:g}) produced a non-finite result")
    return float(result)


def _evaluate(expr: Expr, env: Mapping[str, float]) -> float:
    if isinstance(expr, Number):
        try:
            value = float(expr.value)
        except OverflowError as exc:
            raise EvaluationError("Numeric literal is too large for double precision") from exc
        if not math.isfinite(value):
            raise EvaluationError("Numeric literal is too large for double precision")
        return value
    if isinstance(expr, Constant):
        return _CONSTANT_VALUES[expr.name]
    if isinstance(expr, Symbol):
        if expr.name not in env:
            raise EvaluationError(f"Unbound variable '{expr.name}'")
        return env[expr.name]
    if isinstance(expr, Neg):
        result = -_evaluate(expr.operand, env)
        if not math.isfinite(result):
            raise EvaluationError("Negation produced a non-finite result")
        return result
    if isinstance(expr, Add):
        result = _evaluate(expr.left, env) + _evaluate(expr.right, env)
        if not math.isfinite(result):
            raise EvaluationError("Addition produced a non-finite result")
        return result
    if isinstance(expr, Sub):
        result = _evaluate(expr.left, env) - _evaluate(expr.right, env)
        if not math.isfinite(result):
            raise EvaluationError("Subtraction produced a non-finite result")
        return result
    if isinstance(expr, Mul):
        result = _evaluate(expr.left, env) * _evaluate(expr.right, env)
        if not math.isfinite(result):
            raise EvaluationError("Multiplication produced a non-finite result")
        return result
    if isinstance(expr, Div):
        numerator = _evaluate(expr.numerator, env)
        denominator = _evaluate(expr.denominator, env)
        if denominator == 0.0:
            raise EvaluationError("Division by zero")
        result = numerator / denominator
        if not math.isfinite(result):
            raise EvaluationError("Division produced a non-finite result")
        return result
    if isinstance(expr, Pow):
        return _pow(_evaluate(expr.base, env), _evaluate(expr.exponent, env))
    if isinstance(expr, Func):
        return _call_function(expr.name, _evaluate(expr.arg, env))
    raise TypeError(f"Unsupported expression node: {type(expr).__name__}")


def evaluate(expr: Expr, env: Mapping[str, object] | None = None) -> float:
    """Evaluate ``expr`` numerically using variables supplied in ``env``."""
    validate_expr(expr)
    prepared = _prepare_env(env)
    try:
        result = _evaluate(expr, prepared)
    except RecursionError as exc:
        raise EvaluationError("Expression is too deeply nested to evaluate") from exc
    if isinstance(result, complex):
        raise DomainError("Expression evaluated to a complex value")
    if not math.isfinite(result):
        raise EvaluationError("Expression evaluated to a non-finite value")
    return float(result)


def bind(expr: Expr, var: str | Symbol = "x") -> Callable[[float], float]:
    """Compile ``expr`` into a callable of one real variable."""
    validate_expr(expr)
    name = var_name(var)
    extra = free_symbols(expr) - {name}
    if extra:
        names = ", ".join(sorted(extra))
        raise EvaluationError(f"Expression contains unbound variable(s): {names}")

    def function(value: float) -> float:
        return evaluate(expr, {name: value})

    return function
