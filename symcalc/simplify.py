"""Algebraic simplification and expansion over the expression AST.

The simplifier produces a deterministic normal form built from ``Number``,
``Constant``, ``Symbol``, ``Func``, ``Pow``, ``Mul`` and ``Add``.  It folds
exact rational arithmetic, combines like terms and equal bases, applies
safe power identities and evaluates a small set of exact special values.
It is intentionally conservative: it does not assume unknown symbols are
positive unless an identity is valid for all real values in the domain.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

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
    validate_expr,
)
from .errors import EvaluationError

_ONE = Number(Fraction(1))
_ZERO = Number(Fraction(0))
_MINUS_ONE = Number(Fraction(-1))


def _expr_sort_key(expr: Expr) -> tuple:
    if isinstance(expr, Number):
        return (0, expr.value)
    if isinstance(expr, Constant):
        return (1, expr.name)
    if isinstance(expr, Symbol):
        return (2, expr.name)
    if isinstance(expr, Func):
        return (3, expr.name, _expr_sort_key(expr.arg))
    if isinstance(expr, Pow):
        return (4, _expr_sort_key(expr.base), _expr_sort_key(expr.exponent))
    if isinstance(expr, Mul):
        return (5, _expr_sort_key(expr.left), _expr_sort_key(expr.right))
    if isinstance(expr, Add):
        return (6, _expr_sort_key(expr.left), _expr_sort_key(expr.right))
    if isinstance(expr, Neg):
        return (7, _expr_sort_key(expr.operand))
    if isinstance(expr, Sub):
        return (8, _expr_sort_key(expr.left), _expr_sort_key(expr.right))
    if isinstance(expr, Div):
        return (9, _expr_sort_key(expr.numerator), _expr_sort_key(expr.denominator))
    return (99, type(expr).__name__)


def _factor_sort_key(base: Expr) -> tuple:
    if isinstance(base, (Number, Constant)):
        return (0, _expr_sort_key(base))
    if isinstance(base, Symbol):
        return (1, _expr_sort_key(base))
    if isinstance(base, Func):
        return (2, _expr_sort_key(base))
    if isinstance(base, Add):
        return (4, _expr_sort_key(base))
    return (3, _expr_sort_key(base))


def _mul_chain(factors: list[Expr]) -> Expr:
    node = factors[0]
    for factor in factors[1:]:
        node = Mul(node, factor)
    return node


def _integer_nth_root(value: int, degree: int) -> int | None:
    if value < 0 or degree <= 0:
        return None
    if value in (0, 1) or degree == 1:
        return value
    if degree > 64:
        return None
    low, high = 1, 1
    while high**degree < value:
        high *= 2
    while low <= high:
        mid = (low + high) // 2
        power = mid**degree
        if power == value:
            return mid
        if power < value:
            low = mid + 1
        else:
            high = mid - 1
    return None


def _exact_rational_power(base: Fraction, exponent: Fraction) -> Fraction | None:
    if exponent.denominator == 1:
        power = exponent.numerator
        if abs(power) > 1000:
            return None
        if base == 0:
            if power > 0:
                return Fraction(0)
            return None
        return base**power
    if base < 0 or base == 0:
        return None
    numerator_root = _integer_nth_root(base.numerator, exponent.denominator)
    denominator_root = _integer_nth_root(base.denominator, exponent.denominator)
    if numerator_root is None or denominator_root is None:
        return None
    root = Fraction(numerator_root, denominator_root)
    if abs(exponent.numerator) > 1000:
        return None
    return root**exponent.numerator


def _add_exponents(first: Expr, second: Expr) -> Expr:
    if isinstance(first, Number) and isinstance(second, Number):
        return Number(first.value + second.value)
    return _simplify(Add(first, second))


def _mul_exponents(first: Expr, second: Expr) -> Expr:
    if isinstance(first, Number) and isinstance(second, Number):
        return Number(first.value * second.value)
    return _simplify(Mul(first, second))


def _split_term(expr: Expr) -> tuple[Fraction, dict[Expr, Expr]]:
    """Split an expression into a rational coefficient and base/exponent map."""
    coefficient = Fraction(1)
    factors: dict[Expr, Expr] = {}

    def merge(base: Expr, exponent: Expr) -> None:
        if isinstance(exponent, Number) and exponent.value == 0:
            return
        if base in factors:
            factors[base] = _add_exponents(factors[base], exponent)
            if isinstance(factors[base], Number) and factors[base].value == 0:
                del factors[base]
        else:
            factors[base] = exponent

    def visit(node: Expr) -> None:
        nonlocal coefficient
        if isinstance(node, Number):
            coefficient *= node.value
            return
        if isinstance(node, Mul):
            visit(node.left)
            visit(node.right)
            return
        if isinstance(node, Neg):
            coefficient *= -1
            visit(node.operand)
            return
        if isinstance(node, Div):
            visit(node.numerator)
            merge(node.denominator, _MINUS_ONE)
            return
        if isinstance(node, Pow):
            merge(node.base, node.exponent)
            return
        merge(node, _ONE)

    visit(expr)
    return coefficient, factors


def _build_mul(coefficient: Fraction, factors: dict[Expr, Expr]) -> Expr:
    if coefficient == 0:
        return _ZERO
    cleaned = {
        base: exponent
        for base, exponent in factors.items()
        if not (isinstance(exponent, Number) and exponent.value == 0)
    }
    if not cleaned:
        return Number(coefficient)
    ordered = sorted(cleaned.items(), key=lambda item: _factor_sort_key(item[0]))
    pieces: list[Expr] = []
    for base, exponent in ordered:
        if isinstance(exponent, Number) and exponent.value == 1:
            pieces.append(base)
        else:
            pieces.append(Pow(base, exponent))
    product = _mul_chain(pieces)
    if coefficient == 1:
        return product
    return Mul(Number(coefficient), product)


def _term_degree(factors: tuple[tuple[Expr, Expr], ...]) -> Fraction:
    degree = Fraction(0)
    for base, exponent in factors:
        if isinstance(base, (Number, Constant)) and isinstance(exponent, Number):
            continue
        if isinstance(exponent, Number):
            degree += exponent.value
        else:
            degree += 1
    return degree


def _exponent_sort_key(exponent: Expr) -> tuple:
    if isinstance(exponent, Number):
        return (0, -exponent.value)
    return (1, _expr_sort_key(exponent))


def _term_sort_key(key: tuple[tuple[Expr, Expr], ...]) -> tuple:
    return (
        -_term_degree(key),
        tuple((_factor_sort_key(base), _exponent_sort_key(exp)) for base, exp in key),
    )


def _add_simplified(first: Expr, second: Expr) -> Expr:
    combined: dict[tuple[tuple[Expr, Expr], ...], Fraction] = {}

    def collect(expr: Expr) -> None:
        if isinstance(expr, Add):
            collect(expr.left)
            collect(expr.right)
            return
        coefficient, factors = _split_term(expr)
        if coefficient == 0:
            return
        key = tuple(sorted(factors.items(), key=lambda item: _factor_sort_key(item[0])))
        combined[key] = combined.get(key, Fraction(0)) + coefficient

    collect(first)
    collect(second)
    surviving = [(key, coefficient) for key, coefficient in combined.items() if coefficient != 0]
    if not surviving:
        return _ZERO
    surviving.sort(key=lambda item: _term_sort_key(item[0]))
    terms = [_build_mul(coefficient, dict(key)) for key, coefficient in surviving]
    if len(terms) == 1:
        return terms[0]
    return _add_chain(terms)


def _add_chain(terms: list[Expr]) -> Expr:
    node = terms[0]
    for term in terms[1:]:
        node = Add(node, term)
    return node


def _mul_simplified(first: Expr, second: Expr) -> Expr:
    coeff_a, factors_a = _split_term(first)
    coeff_b, factors_b = _split_term(second)
    coefficient = coeff_a * coeff_b
    if coefficient == 0:
        return _ZERO
    factors = dict(factors_a)
    for base, exponent in factors_b.items():
        if base in factors:
            factors[base] = _add_exponents(factors[base], exponent)
        else:
            factors[base] = exponent
    if coefficient != 1 and len(factors) == 1:
        base, exponent = next(iter(factors.items()))
        if isinstance(base, Add) and isinstance(exponent, Number) and exponent.value == 1:
            scale = Number(coefficient)
            return _add_simplified(
                _mul_simplified(scale, base.left),
                _mul_simplified(scale, base.right),
            )
    return _build_mul(coefficient, factors)


def _pow_simplified(base: Expr, exponent: Expr) -> Expr:
    if isinstance(exponent, Number):
        if exponent.value == 0:
            return _ONE
        if exponent.value == 1:
            return base

    if isinstance(base, Number):
        if base.value == 0:
            if isinstance(exponent, Number):
                if exponent.value > 0:
                    return _ZERO
                raise EvaluationError("Division by zero: zero cannot be raised to a negative power")
            return Pow(base, exponent)
        if base.value == 1:
            return _ONE
        if isinstance(exponent, Number):
            exact = _exact_rational_power(base.value, exponent.value)
            if exact is not None:
                return Number(exact)
        return Pow(base, exponent)

    if isinstance(base, Pow):
        integer_outer = isinstance(exponent, Number) and exponent.value.denominator == 1
        if integer_outer or _is_positive(base.base):
            merged = _mul_exponents(base.exponent, exponent)
            return _pow_simplified(base.base, merged)
        return Pow(base, exponent)

    if isinstance(base, Mul) and isinstance(exponent, Number) and exponent.value.denominator == 1:
        coefficient, factors = _split_term(base)
        result = _pow_simplified(Number(coefficient), exponent) if coefficient != 1 else _ONE
        for factor_base, factor_exp in factors.items():
            powered = _pow_simplified(factor_base, _mul_exponents(factor_exp, exponent))
            result = _mul_simplified(result, powered)
        return result

    return Pow(base, exponent)


def _pi_coefficient(expr: Expr) -> Fraction | None:
    if isinstance(expr, Constant) and expr.name == "pi":
        return Fraction(1)
    if isinstance(expr, Mul):
        coefficient, factors = _split_term(expr)
        if len(factors) == 1 and Constant("pi") in factors:
            exponent = factors[Constant("pi")]
            if isinstance(exponent, Number) and exponent.value == 1:
                return coefficient
    return None


def _pi_times(coefficient: Fraction) -> Expr:
    if coefficient == 0:
        return _ZERO
    if coefficient == 1:
        return Constant("pi")
    if coefficient == -1:
        return Mul(_MINUS_ONE, Constant("pi"))
    return Mul(Number(coefficient), Constant("pi"))


_SIN_PI_TABLE = {
    Fraction(0): Fraction(0),
    Fraction(1, 6): Fraction(1, 2),
    Fraction(1, 2): Fraction(1),
    Fraction(5, 6): Fraction(1, 2),
    Fraction(1): Fraction(0),
    Fraction(7, 6): Fraction(-1, 2),
    Fraction(3, 2): Fraction(-1),
    Fraction(11, 6): Fraction(-1, 2),
}
_COS_PI_TABLE = {
    Fraction(0): Fraction(1),
    Fraction(1, 3): Fraction(1, 2),
    Fraction(1, 2): Fraction(0),
    Fraction(2, 3): Fraction(-1, 2),
    Fraction(1): Fraction(-1),
    Fraction(4, 3): Fraction(-1, 2),
    Fraction(3, 2): Fraction(0),
    Fraction(5, 3): Fraction(1, 2),
}
_TAN_PI_TABLE = {
    Fraction(0): Fraction(0),
    Fraction(1, 4): Fraction(1),
    Fraction(3, 4): Fraction(-1),
    Fraction(1): Fraction(0),
    Fraction(5, 4): Fraction(1),
    Fraction(7, 4): Fraction(-1),
}


def _exact_func_value(name: str, arg: Expr) -> Expr | None:
    if isinstance(arg, Number) and arg.value == 0:
        if name in ("sin", "tan", "sinh", "tanh", "asin", "atan"):
            return _ZERO
        if name in ("cos", "cosh"):
            return _ONE
        if name == "acos":
            return _pi_times(Fraction(1, 2))

    pi_coefficient = _pi_coefficient(arg)
    if pi_coefficient is not None:
        if name == "sin":
            residue = pi_coefficient % 2
            if residue in _SIN_PI_TABLE:
                return Number(_SIN_PI_TABLE[residue])
        elif name == "cos":
            residue = pi_coefficient % 2
            if residue in _COS_PI_TABLE:
                return Number(_COS_PI_TABLE[residue])
        elif name == "tan":
            residue = pi_coefficient % 1
            if residue in _TAN_PI_TABLE:
                return Number(_TAN_PI_TABLE[residue])
        return None

    if name in ("asin", "acos", "atan") and isinstance(arg, Number):
        if arg.value == 1:
            if name == "asin":
                return _pi_times(Fraction(1, 2))
            if name == "acos":
                return _ZERO
            return _pi_times(Fraction(1, 4))
        if arg.value == -1:
            if name == "asin":
                return _pi_times(Fraction(-1, 2))
            if name == "acos":
                return _pi_times(Fraction(1))
            return _pi_times(Fraction(-1, 4))
    return None


def _func_simplified(name: str, arg: Expr) -> Expr:
    if name == "log":
        name = "ln"
    if name == "sqrt":
        return _pow_simplified(arg, Number(Fraction(1, 2)))

    if name == "abs":
        if isinstance(arg, Number):
            return Number(abs(arg.value))
        if _is_nonnegative(arg):
            return arg
        if isinstance(arg, Func) and arg.name == "abs":
            return arg
        if isinstance(arg, Mul):
            coefficient, factors = _split_term(arg)
            if coefficient < 0:
                positive = _build_mul(-coefficient, factors)
                return _func_simplified("abs", positive)
        return Func("abs", arg)

    if name == "ln":
        if isinstance(arg, Number) and arg.value == 1:
            return _ZERO
        if isinstance(arg, Constant) and arg.name == "e":
            return _ONE
        if isinstance(arg, Func) and arg.name == "exp":
            return arg.arg
        if isinstance(arg, Pow) and isinstance(arg.base, Constant) and arg.base.name == "e":
            return arg.exponent
        return Func("ln", arg)

    if name == "exp":
        if isinstance(arg, Number) and arg.value == 0:
            return _ONE
        if isinstance(arg, Func) and arg.name == "ln":
            return arg.arg
        if isinstance(arg, Pow) and isinstance(arg.base, Constant) and arg.base.name == "e":
            return arg.exponent
        return Func("exp", arg)

    exact = _exact_func_value(name, arg)
    if exact is not None:
        return exact
    return Func(name, arg)


def _iter_add_terms(expr: Expr):
    if isinstance(expr, Add):
        yield from _iter_add_terms(expr.left)
        yield from _iter_add_terms(expr.right)
    else:
        yield expr


def _factor_nonnegative(base: Expr, exponent: Expr) -> bool:
    if isinstance(exponent, Number) and exponent.value.denominator == 1 and exponent.value.numerator % 2 == 0:
        return True
    if _is_positive(base):
        return True
    if _is_nonnegative(base) and isinstance(exponent, Number) and exponent.value > 0:
        return True
    return False


def _factor_positive(base: Expr, exponent: Expr) -> bool:
    return _is_positive(base)


def _term_nonnegative(term: Expr) -> bool:
    coefficient, factors = _split_term(term)
    if coefficient < 0:
        return False
    if coefficient == 0:
        return True
    return all(_factor_nonnegative(base, exponent) for base, exponent in factors.items())


def _term_positive(term: Expr) -> bool:
    coefficient, factors = _split_term(term)
    if coefficient <= 0:
        return False
    return all(_factor_positive(base, exponent) for base, exponent in factors.items())


def _is_nonnegative(expr: Expr) -> bool:
    if isinstance(expr, Number):
        return expr.value >= 0
    if isinstance(expr, Constant):
        return True
    if isinstance(expr, Symbol):
        return False
    if isinstance(expr, Func):
        return expr.name in ("abs", "exp", "cosh")
    if isinstance(expr, Pow):
        return _factor_nonnegative(expr.base, expr.exponent)
    if isinstance(expr, Mul):
        return _term_nonnegative(expr)
    if isinstance(expr, Add):
        return all(_term_nonnegative(term) for term in _iter_add_terms(expr))
    return False


def _is_positive(expr: Expr) -> bool:
    if isinstance(expr, Number):
        return expr.value > 0
    if isinstance(expr, Constant):
        return True
    if isinstance(expr, Symbol):
        return False
    if isinstance(expr, Func):
        return expr.name in ("exp", "cosh")
    if isinstance(expr, Pow):
        return _is_positive(expr.base)
    if isinstance(expr, Mul):
        return _term_positive(expr)
    if isinstance(expr, Add):
        terms = list(_iter_add_terms(expr))
        return all(_term_nonnegative(term) for term in terms) and any(_term_positive(term) for term in terms)
    return False


@lru_cache(maxsize=8192)
def _simplify(expr: Expr) -> Expr:
    if isinstance(expr, (Number, Constant, Symbol)):
        return expr
    if isinstance(expr, Neg):
        return _mul_simplified(_MINUS_ONE, _simplify(expr.operand))
    if isinstance(expr, Add):
        return _add_simplified(_simplify(expr.left), _simplify(expr.right))
    if isinstance(expr, Sub):
        negative_right = _mul_simplified(_MINUS_ONE, _simplify(expr.right))
        return _add_simplified(_simplify(expr.left), negative_right)
    if isinstance(expr, Mul):
        return _mul_simplified(_simplify(expr.left), _simplify(expr.right))
    if isinstance(expr, Div):
        numerator = _simplify(expr.numerator)
        denominator = _simplify(expr.denominator)
        if isinstance(denominator, Number) and denominator.value == 0:
            raise EvaluationError("Division by zero")
        return _mul_simplified(numerator, _pow_simplified(denominator, _MINUS_ONE))
    if isinstance(expr, Pow):
        return _pow_simplified(_simplify(expr.base), _simplify(expr.exponent))
    if isinstance(expr, Func):
        return _func_simplified(expr.name, _simplify(expr.arg))
    raise TypeError(f"Unsupported expression node: {type(expr).__name__}")


def simplify(expr: Expr) -> Expr:
    """Return a simplified, canonicalized copy of ``expr``."""
    return _simplify(validate_expr(expr))


def _distribute_mul(first: Expr, second: Expr) -> Expr:
    if isinstance(first, Add):
        return _add_simplified(_distribute_mul(first.left, second), _distribute_mul(first.right, second))
    if isinstance(second, Add):
        return _add_simplified(_distribute_mul(first, second.left), _distribute_mul(first, second.right))
    return _mul_simplified(first, second)


@lru_cache(maxsize=4096)
def _expand(expr: Expr) -> Expr:
    if isinstance(expr, (Number, Constant, Symbol)):
        return expr
    if isinstance(expr, Neg):
        return _mul_simplified(_MINUS_ONE, _expand(expr.operand))
    if isinstance(expr, Add):
        return _add_simplified(_expand(expr.left), _expand(expr.right))
    if isinstance(expr, Sub):
        return _add_simplified(_expand(expr.left), _mul_simplified(_MINUS_ONE, _expand(expr.right)))
    if isinstance(expr, Mul):
        return _distribute_mul(_expand(expr.left), _expand(expr.right))
    if isinstance(expr, Div):
        return _mul_simplified(_expand(expr.numerator), _pow_simplified(_expand(expr.denominator), _MINUS_ONE))
    if isinstance(expr, Pow):
        base = _expand(expr.base)
        exponent = _expand(expr.exponent)
        if (
            isinstance(base, Add)
            and isinstance(exponent, Number)
            and exponent.value.denominator == 1
            and exponent.value >= 0
            and exponent.value <= 64
        ):
            result: Expr = _ONE
            for _ in range(exponent.value.numerator):
                result = _distribute_mul(result, base)
            return result
        return _pow_simplified(base, exponent)
    if isinstance(expr, Func):
        return _func_simplified(expr.name, _expand(expr.arg))
    raise TypeError(f"Unsupported expression node: {type(expr).__name__}")


def expand(expr: Expr) -> Expr:
    """Distribute products and non-negative integer powers over sums."""
    return _expand(validate_expr(expr))
