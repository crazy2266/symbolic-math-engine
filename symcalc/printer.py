"""Human-readable, re-parseable string rendering of expression trees."""

from __future__ import annotations

from fractions import Fraction

from .ast import Add, Constant, Div, Expr, Func, Mul, Neg, Number, Pow, Sub, Symbol, validate_expr

_ADD = 10
_MUL = 20
_UNARY = 25
_POW = 30
_ATOM = 40


def _fraction_text(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def _as_text(expr: Expr, required: int) -> str:
    text, precedence = _fmt(expr)
    if precedence < required:
        return f"({text})"
    return text


def _flatten_mul(expr: Expr) -> list[Expr]:
    if isinstance(expr, Mul):
        return _flatten_mul(expr.left) + _flatten_mul(expr.right)
    return [expr]


def _sign_of(expr: Expr) -> int:
    """Return -1, 0, or 1 if the top-level sign is structurally obvious."""
    if isinstance(expr, Number):
        return (expr.value > 0) - (expr.value < 0)
    if isinstance(expr, Neg):
        return -_sign_of(expr.operand)
    if isinstance(expr, Mul):
        sign = 1
        for factor in _flatten_mul(expr):
            factor_sign = _sign_of(factor)
            if factor_sign == 0:
                return 0
            sign *= factor_sign
        return sign
    if isinstance(expr, Div):
        return _sign_of(expr.numerator) * _sign_of(expr.denominator)
    return 1


def _strip_sign(expr: Expr) -> Expr:
    """Remove one leading structural minus sign from ``expr``."""
    if isinstance(expr, Number):
        return Number(-expr.value)
    if isinstance(expr, Neg):
        return expr.operand
    if isinstance(expr, Mul):
        factors = _flatten_mul(expr)
        for index, factor in enumerate(factors):
            if _sign_of(factor) == -1:
                factors[index] = _strip_sign(factor)
                break
        result = factors[0]
        for factor in factors[1:]:
            result = Mul(result, factor)
        return result
    if isinstance(expr, Div):
        if _sign_of(expr.numerator) == -1:
            return Div(_strip_sign(expr.numerator), expr.denominator)
        if _sign_of(expr.denominator) == -1:
            return Div(expr.numerator, _strip_sign(expr.denominator))
    return expr


def _collect_terms(expr: Expr, sign: int, out: list[tuple[int, Expr]]) -> None:
    if isinstance(expr, Add):
        _collect_terms(expr.left, sign, out)
        _collect_terms(expr.right, sign, out)
    elif isinstance(expr, Sub):
        _collect_terms(expr.left, sign, out)
        _collect_terms(expr.right, -sign, out)
    elif isinstance(expr, Neg):
        _collect_terms(expr.operand, -sign, out)
    else:
        out.append((sign, expr))


def _print_mul_positive(expr: Expr) -> str:
    """Print a Mul/atom assuming its overall leading sign has been removed."""
    coefficient = Fraction(1)
    number_factors: list[Fraction] = []
    numerator_factors: list[Expr] = []
    denominator_factors: list[Expr] = []

    def add_factor(factor: Expr) -> None:
        nonlocal coefficient
        if isinstance(factor, Mul):
            for sub in _flatten_mul(factor):
                add_factor(sub)
            return
        if isinstance(factor, Number):
            number_factors.append(factor.value)
            coefficient *= factor.value
            return
        if isinstance(factor, Neg):
            coefficient *= -1
            add_factor(factor.operand)
            return
        if isinstance(factor, Div):
            add_factor(factor.numerator)
            if isinstance(factor.denominator, Mul):
                for sub in _flatten_mul(factor.denominator):
                    denominator_factors.append(sub)
            else:
                denominator_factors.append(factor.denominator)
            return
        if isinstance(factor, Pow) and isinstance(factor.exponent, Number) and factor.exponent.value < 0:
            positive_exp = Number(-factor.exponent.value)
            if positive_exp.value == 1:
                denominator_factors.append(factor.base)
            else:
                denominator_factors.append(Pow(factor.base, positive_exp))
            return
        numerator_factors.append(factor)

    add_factor(expr)
    if coefficient == 0:
        return "0"

    sign = -1 if coefficient < 0 else 1
    multiple_numbers = len(number_factors) > 1
    if multiple_numbers:
        numerator_factors = [Number(abs(value)) for value in number_factors] + numerator_factors
        coefficient = Fraction(1)
    else:
        coefficient = abs(coefficient)

    numerator_pieces: list[str] = []
    if coefficient.numerator != 1 or not numerator_factors:
        numerator_pieces.append(str(coefficient.numerator))
    for factor in numerator_factors:
        numerator_pieces.append(_as_text(factor, _MUL))
    numerator_text = "*".join(numerator_pieces) if numerator_pieces else "1"

    denominator_pieces: list[str] = []
    if coefficient.denominator != 1:
        denominator_pieces.append(str(coefficient.denominator))
    for factor in denominator_factors:
        denominator_pieces.append(_as_text(factor, _POW))

    if not denominator_pieces:
        core = numerator_text
    else:
        denominator_text = "*".join(denominator_pieces)
        if len(denominator_pieces) > 1:
            denominator_text = f"({denominator_text})"
        core = f"{numerator_text}/{denominator_text}"

    return f"-{core}" if sign < 0 else core


def _print_sum(expr: Expr) -> str:
    terms: list[tuple[int, Expr]] = []
    _collect_terms(expr, 1, terms)
    rendered: list[tuple[int, str]] = []
    for outer_sign, term in terms:
        inner_sign = _sign_of(term)
        if inner_sign == 0:
            continue
        positive_term = _strip_sign(term) if inner_sign < 0 else term
        rendered.append((outer_sign * inner_sign, _print_positive_term(positive_term)))
    if not rendered:
        return "0"
    pieces: list[str] = []
    for index, (sign, text) in enumerate(rendered):
        if index == 0:
            pieces.append(f"-{text}" if sign < 0 else text)
        else:
            pieces.append(f" - {text}" if sign < 0 else f" + {text}")
    return "".join(pieces)


def _print_positive_term(expr: Expr) -> str:
    if isinstance(expr, Mul):
        return _print_mul_positive(expr)
    if isinstance(expr, Number):
        return _fraction_text(expr.value)
    if isinstance(expr, Div):
        return _print_mul_positive(expr)
    return _fmt(expr)[0]


def _format_exponent(expr: Expr) -> str:
    if isinstance(expr, Number):
        if expr.value.denominator == 1 and expr.value >= 0:
            return str(expr.value.numerator)
        return f"({_fraction_text(expr.value)})"
    if isinstance(expr, (Symbol, Constant)):
        return expr.name
    return f"({_fmt(expr)[0]})"


def _print_pow(expr: Pow) -> tuple[str, int]:
    base, exponent = expr.base, expr.exponent
    if isinstance(exponent, Number) and exponent.value < 0:
        positive_exp = Number(-exponent.value)
        if positive_exp.value == 1:
            denominator = _as_text(base, _POW)
        else:
            denominator = _fmt(Pow(base, positive_exp))[0]
        return f"1/{denominator}", _MUL
    if isinstance(exponent, Number) and exponent.value == Fraction(1, 2):
        return f"sqrt({_fmt(base)[0]})", _ATOM
    base_text = _as_text(base, _POW + 1)
    exponent_text = _format_exponent(exponent)
    return f"{base_text}^{exponent_text}", _POW


def _print_div(expr: Div) -> tuple[str, int]:
    numerator = _as_text(expr.numerator, _MUL)
    denominator = _as_text(expr.denominator, _POW)
    return f"{numerator}/{denominator}", _MUL


def _fmt(expr: Expr) -> tuple[str, int]:
    if isinstance(expr, Number):
        text = _fraction_text(expr.value)
        if expr.value < 0:
            return text, _UNARY
        if expr.value.denominator != 1:
            return text, _MUL
        return text, _ATOM
    if isinstance(expr, (Constant, Symbol)):
        return expr.name, _ATOM
    if isinstance(expr, Func):
        return f"{expr.name}({_fmt(expr.arg)[0]})", _ATOM
    if isinstance(expr, Pow):
        return _print_pow(expr)
    if isinstance(expr, Div):
        return _print_div(expr)
    if isinstance(expr, Mul):
        sign = _sign_of(expr)
        if sign < 0:
            return f"-{_print_mul_positive(_strip_sign(expr))}", _UNARY
        return _print_mul_positive(expr), _MUL
    if isinstance(expr, (Add, Sub, Neg)):
        return _print_sum(expr), _ADD
    raise TypeError(f"Unsupported expression node: {type(expr).__name__}")


def to_string(expr: Expr) -> str:
    """Render an expression as a string that can be parsed back."""
    validate_expr(expr)
    return _fmt(expr)[0]
