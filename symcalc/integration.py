"""Rule-based symbolic indefinite integration.

The integrator is deliberately conservative.  Every supported result is
produced by an explicit calculus rule (table rules, substitution, rational
partial fractions, integration by parts, or exponential/trigonometric
product formulas).  When no rule applies, ``IntegrationError`` is raised;
the engine never returns a guessed antiderivative.
"""

from __future__ import annotations

from fractions import Fraction

from .ast import (
    Add,
    Constant,
    Div,
    Expr,
    Func,
    Mul,
    Number,
    Pow,
    Sub,
    Symbol,
    depends_on,
    free_symbols,
    validate_expr,
    var_name,
)
from .calculus import diff
from .errors import DifferentiationError, IntegrationError
from .printer import to_string
from .rational import CannotIntegrate, as_poly, as_rational, integrate_rational
from .simplify import _expr_sort_key, expand, simplify
from .substitute import substitute

_ZERO = Number(0)
_ONE = Number(1)
_MINUS_ONE = Number(-1)
_LOG_OR_INVERSE = ("ln", "log", "asin", "acos", "atan")


class _Context:
    def __init__(self, max_depth: int = 20) -> None:
        self.max_depth = max_depth
        self.active: set[tuple[str, Expr]] = set()


def _flatten_add(expr: Expr) -> list[Expr]:
    if isinstance(expr, Add):
        return _flatten_add(expr.left) + _flatten_add(expr.right)
    return [expr]


def _flatten_mul(expr: Expr) -> list[Expr]:
    if isinstance(expr, Mul):
        return _flatten_mul(expr.left) + _flatten_mul(expr.right)
    return [expr]


def _product(exprs: list[Expr]) -> Expr:
    if not exprs:
        return _ONE
    result = exprs[0]
    for expr in exprs[1:]:
        result = Mul(result, expr)
    return simplify(result)


def _sum(exprs: list[Expr]) -> Expr:
    if not exprs:
        return _ZERO
    result = exprs[0]
    for expr in exprs[1:]:
        result = Add(result, expr)
    return simplify(result)


def _ln_abs(expr: Expr) -> Expr:
    return simplify(Func("ln", Func("abs", expr)))


def _fresh_symbol(used: set[str], base: str = "u") -> Symbol:
    name = f"_{base}"
    while name in used:
        name = f"_{name}"
    return Symbol(name)


def _linear_parts(expr: Expr, var: str) -> tuple[Expr, Expr] | None:
    """Return (slope, intercept) if ``expr`` is affine in ``var`` with slope != 0."""
    try:
        slope = simplify(diff(expr, var))
    except DifferentiationError:
        return None
    if slope == _ZERO or depends_on(slope, var):
        return None
    intercept = simplify(Sub(expr, Mul(slope, Symbol(var))))
    if depends_on(intercept, var):
        return None
    return slope, intercept


def _quiet_integrate(expr: Expr, var: str, ctx: _Context, depth: int) -> Expr | None:
    try:
        return _integrate(expr, var, ctx, depth + 1)
    except CannotIntegrate:
        return None


def _is_log_or_inverse(expr: Expr) -> bool:
    return isinstance(expr, Func) and expr.name in _LOG_OR_INVERSE


def _is_by_parts_u(expr: Expr) -> bool:
    if _is_log_or_inverse(expr):
        return True
    if (
        isinstance(expr, Pow)
        and isinstance(expr.exponent, Number)
        and expr.exponent.value.denominator == 1
        and expr.exponent.value >= 1
        and _is_log_or_inverse(expr.base)
    ):
        return True
    return False


def _try_table(expr: Expr, var: str) -> Expr | None:
    symbol = Symbol(var)
    if isinstance(expr, Pow):
        base, exponent = expr.base, expr.exponent
        if not depends_on(exponent, var):
            linear = _linear_parts(base, var)
            if linear is None:
                return None
            slope, _ = linear
            if isinstance(exponent, Number) and exponent.value == -1:
                return simplify(Div(_ln_abs(base), slope))
            new_exponent = simplify(Add(exponent, _ONE))
            denominator = simplify(Mul(slope, new_exponent))
            return simplify(Div(Pow(base, new_exponent), denominator))
        if not depends_on(base, var):
            linear = _linear_parts(exponent, var)
            if linear is None:
                return None
            slope, _ = linear
            if isinstance(base, Number) and base.value <= 0:
                raise CannotIntegrate(
                    "a constant base raised to a variable exponent must be positive over the reals"
                )
            log_base = simplify(Func("ln", base))
            return simplify(Div(Pow(base, exponent), simplify(Mul(slope, log_base))))
        return None

    if isinstance(expr, Func):
        name = expr.name
        argument = expr.arg
        linear = _linear_parts(argument, var)
        if linear is None:
            return None
        slope, _ = linear
        if name == "sin":
            primitive = simplify(Mul(_MINUS_ONE, Func("cos", argument)))
        elif name == "cos":
            primitive = Func("sin", argument)
        elif name == "tan":
            primitive = simplify(Mul(_MINUS_ONE, _ln_abs(Func("cos", argument))))
        elif name == "sinh":
            primitive = Func("cosh", argument)
        elif name == "cosh":
            primitive = Func("sinh", argument)
        elif name == "tanh":
            primitive = Func("ln", Func("cosh", argument))
        elif name == "exp":
            primitive = Func("exp", argument)
        elif name in ("ln", "log"):
            primitive = Sub(Mul(argument, Func("ln", argument)), argument)
        elif name == "asin":
            primitive = Add(
                Mul(argument, Func("asin", argument)),
                Pow(Sub(_ONE, Pow(argument, Number(2))), Number(Fraction(1, 2))),
            )
        elif name == "acos":
            primitive = Sub(
                Mul(argument, Func("acos", argument)),
                Pow(Sub(_ONE, Pow(argument, Number(2))), Number(Fraction(1, 2))),
            )
        elif name == "atan":
            primitive = Sub(
                Mul(argument, Func("atan", argument)),
                Mul(
                    Number(Fraction(1, 2)),
                    Func("ln", Add(_ONE, Pow(argument, Number(2)))),
                ),
            )
        else:
            return None
        return simplify(Div(primitive, slope))
    return None


def _sin_cos_power_primitive(name: str, power: int, argument: Expr) -> Expr:
    if power == 0:
        return argument
    if name == "sin":
        if power == 1:
            return simplify(Mul(_MINUS_ONE, Func("cos", argument)))
        previous = _sin_cos_power_primitive(name, power - 2, argument)
        term = Div(
            Mul(
                Mul(_MINUS_ONE, Pow(Func("sin", argument), Number(power - 1))),
                Func("cos", argument),
            ),
            Number(power),
        )
        return simplify(Add(term, Mul(Number(Fraction(power - 1, power)), previous)))
    if power == 1:
        return Func("sin", argument)
    previous = _sin_cos_power_primitive(name, power - 2, argument)
    term = Div(
        Mul(Pow(Func("cos", argument), Number(power - 1)), Func("sin", argument)),
        Number(power),
    )
    return simplify(Add(term, Mul(Number(Fraction(power - 1, power)), previous)))


def _tan_power_primitive(power: int, argument: Expr) -> Expr:
    if power == 0:
        return argument
    if power == 1:
        return simplify(Mul(_MINUS_ONE, _ln_abs(Func("cos", argument))))
    previous = _tan_power_primitive(power - 2, argument)
    term = Div(Pow(Func("tan", argument), Number(power - 1)), Number(power - 1))
    return simplify(Sub(term, previous))


def _try_trig_power(expr: Expr, var: str) -> Expr | None:
    if not isinstance(expr, Pow) or not isinstance(expr.base, Func):
        return None
    function = expr.base
    if function.name not in ("sin", "cos", "tan"):
        return None
    if not isinstance(expr.exponent, Number) or expr.exponent.value.denominator != 1:
        return None
    power = expr.exponent.value.numerator
    linear = _linear_parts(function.arg, var)
    if linear is None:
        return None
    slope, _ = linear
    argument = function.arg
    if power == -2 and function.name == "cos":
        return simplify(Div(Func("tan", argument), slope))
    if power == -2 and function.name == "sin":
        primitive = simplify(Div(Mul(_MINUS_ONE, Func("cos", argument)), Func("sin", argument)))
        return simplify(Div(primitive, slope))
    if power == -1 and function.name == "cos":
        primitive = Sub(_ln_abs(Add(_ONE, Func("sin", argument))), _ln_abs(Func("cos", argument)))
        return simplify(Div(primitive, slope))
    if power == -1 and function.name == "sin":
        primitive = Sub(_ln_abs(Sub(_ONE, Func("cos", argument))), _ln_abs(Func("sin", argument)))
        return simplify(Div(primitive, slope))
    if power == -1 and function.name == "tan":
        return simplify(Div(_ln_abs(Func("sin", argument)), slope))
    if power < 2 or power > 50:
        return None
    if function.name in ("sin", "cos"):
        primitive = _sin_cos_power_primitive(function.name, power, argument)
    else:
        primitive = _tan_power_primitive(power, argument)
    return simplify(Div(primitive, slope))


def _try_quadratic_radical(expr: Expr, var: str) -> Expr | None:
    """Integrate sqrt(quadratic) and 1/sqrt(quadratic) over rational coefficients."""
    if not isinstance(expr, Pow) or not isinstance(expr.exponent, Number):
        return None
    exponent = expr.exponent.value
    if exponent not in (Fraction(1, 2), Fraction(-1, 2)):
        return None
    polynomial = as_poly(expand(expr.base), var)
    if polynomial is None or polynomial.degree != 2:
        return None
    c_coeff, b_coeff, a_coeff = polynomial.coeffs
    shift = b_coeff / (2 * a_coeff)
    constant = c_coeff - b_coeff * b_coeff / (4 * a_coeff)
    symbol = Symbol(var)
    u = simplify(Add(symbol, Number(shift)))
    base_simplified = simplify(expr.base)
    half = Number(Fraction(1, 2))

    if exponent == Fraction(-1, 2):
        if a_coeff > 0 and constant > 0:
            sqrt_a = simplify(Pow(Number(a_coeff), half))
            c_squared = constant / a_coeff
            root = Pow(simplify(Add(Pow(u, Number(2)), Number(c_squared))), half)
            inside = simplify(Add(u, root))
            return simplify(Div(Func("ln", inside), sqrt_a))
        if a_coeff < 0 and constant > 0:
            abs_a = -a_coeff
            sqrt_abs_a = simplify(Pow(Number(abs_a), half))
            a_squared = constant / abs_a
            inverse_a = simplify(Pow(Number(a_squared), Number(Fraction(-1, 2))))
            argument = simplify(Mul(u, inverse_a))
            return simplify(Div(Func("asin", argument), sqrt_abs_a))
        if a_coeff > 0 and constant < 0:
            sqrt_a = simplify(Pow(Number(a_coeff), half))
            c_squared = -constant / a_coeff
            root = Pow(simplify(Sub(Pow(u, Number(2)), Number(c_squared))), half)
            inside = simplify(Add(u, root))
            return simplify(Div(_ln_abs(inside), sqrt_a))
        raise CannotIntegrate("quadratic under a reciprocal square root is not positive on an interval")

    if a_coeff > 0 and constant > 0:
        sqrt_a = simplify(Pow(Number(a_coeff), half))
        c_squared = constant / a_coeff
        root_argument = simplify(Add(Pow(u, Number(2)), Number(c_squared)))
        root = Pow(root_argument, half)
        logarithm = Func("ln", simplify(Add(u, root)))
        inner = simplify(Add(Mul(u, root), Mul(Number(c_squared), logarithm)))
        return simplify(Mul(half, Mul(sqrt_a, inner)))
    if a_coeff > 0 and constant < 0:
        sqrt_a = simplify(Pow(Number(a_coeff), half))
        c_squared = -constant / a_coeff
        root_argument = simplify(Sub(Pow(u, Number(2)), Number(c_squared)))
        root = Pow(root_argument, half)
        logarithm = _ln_abs(simplify(Add(u, root)))
        inner = simplify(Sub(Mul(u, root), Mul(Number(c_squared), logarithm)))
        return simplify(Mul(half, Mul(sqrt_a, inner)))
    if a_coeff < 0 and constant > 0:
        abs_a = -a_coeff
        sqrt_abs_a = simplify(Pow(Number(abs_a), half))
        a_squared = constant / abs_a
        inverse_a = simplify(Pow(Number(a_squared), Number(Fraction(-1, 2))))
        argument = simplify(Mul(u, inverse_a))
        root = Pow(base_simplified, half)
        arcsin_term = simplify(Mul(Div(Number(constant), sqrt_abs_a), Func("asin", argument)))
        inner = simplify(Add(Mul(u, root), arcsin_term))
        return simplify(Mul(half, inner))
    raise CannotIntegrate("quadratic under a square root is not non-negative on an interval")


def _exponential_log_derivative(expr: Expr, var: str) -> tuple[Expr, Expr] | None:
    """Return (expr, alpha) where d/dx expr = alpha * expr for exp/base^linear forms."""
    if isinstance(expr, Func) and expr.name == "exp":
        linear = _linear_parts(expr.arg, var)
        if linear is None:
            return None
        return expr, linear[0]
    if isinstance(expr, Pow) and not depends_on(expr.base, var):
        linear = _linear_parts(expr.exponent, var)
        if linear is None:
            return None
        if isinstance(expr.base, Number) and expr.base.value <= 0:
            return None
        log_base = simplify(Func("ln", expr.base))
        return expr, simplify(Mul(linear[0], log_base))
    return None


def _try_exp_trig(expr: Expr, var: str) -> Expr | None:
    if not isinstance(expr, Mul):
        return None
    factors = _flatten_mul(expr)
    if len(factors) != 2:
        return None
    exponential = None
    trigonometric = None
    for factor in factors:
        candidate = _exponential_log_derivative(factor, var)
        if candidate is not None and exponential is None:
            exponential = candidate
        elif isinstance(factor, Func) and factor.name in ("sin", "cos") and trigonometric is None:
            trigonometric = factor
    if exponential is None or trigonometric is None:
        return None
    exp_factor, alpha = exponential
    linear = _linear_parts(trigonometric.arg, var)
    if linear is None:
        return None
    beta = linear[0]
    sine = Func("sin", trigonometric.arg)
    cosine = Func("cos", trigonometric.arg)
    denominator = simplify(Add(Pow(alpha, Number(2)), Pow(beta, Number(2))))
    if trigonometric.name == "sin":
        numerator = Sub(Mul(alpha, sine), Mul(beta, cosine))
    else:
        numerator = Add(Mul(beta, sine), Mul(alpha, cosine))
    return simplify(Div(Mul(exp_factor, numerator), denominator))


def _try_substitution(expr: Expr, var: str, ctx: _Context, depth: int) -> Expr | None:
    candidates: list[Expr] = []
    seen: set[Expr] = set()
    for node in expr.walk():
        if node is expr or isinstance(node, (Number, Constant, Symbol)):
            continue
        if not depends_on(node, var) or node in seen:
            continue
        seen.add(node)
        candidates.append(node)
    candidates.sort(key=lambda node: (node.node_count(), _expr_sort_key(node)))
    for candidate in candidates[:60]:
        try:
            candidate_derivative = simplify(diff(candidate, var))
        except DifferentiationError:
            continue
        if candidate_derivative == _ZERO:
            continue
        quotient = simplify(Div(expr, candidate_derivative))
        temp = _fresh_symbol(free_symbols(expr) | free_symbols(candidate) | {var}, "u")
        replaced = simplify(substitute(quotient, candidate, temp))
        if depends_on(replaced, var):
            continue
        primitive = _quiet_integrate(replaced, temp.name, ctx, depth)
        if primitive is None:
            continue
        result = simplify(substitute(primitive, temp, candidate))
        return result
    return None


def _try_by_parts(expr: Expr, var: str, ctx: _Context, depth: int) -> Expr | None:
    symbol = Symbol(var)
    if _is_by_parts_u(expr):
        u = expr
        v = symbol
        try:
            du = simplify(diff(u, var))
        except DifferentiationError:
            return None
        remainder = simplify(Mul(v, du))
        remainder_integral = _quiet_integrate(remainder, var, ctx, depth)
        if remainder_integral is None:
            return None
        return simplify(Sub(Mul(u, v), remainder_integral))

    if not isinstance(expr, Mul):
        return None
    factors = _flatten_mul(expr)
    choices: list[tuple[Expr, Expr]] = []
    for index, factor in enumerate(factors):
        if _is_by_parts_u(factor):
            rest = _product(factors[:index] + factors[index + 1 :])
            choices.append((factor, rest))
    polynomial_factors: list[Expr] = []
    other_factors: list[Expr] = []
    for factor in factors:
        polynomial = as_poly(expand(factor), var)
        if polynomial is not None and polynomial.degree >= 1:
            polynomial_factors.append(factor)
        else:
            other_factors.append(factor)
    if polynomial_factors and other_factors:
        choices.append((_product(polynomial_factors), _product(other_factors)))

    for u, dv in choices:
        v = _quiet_integrate(dv, var, ctx, depth)
        if v is None:
            continue
        try:
            du = simplify(diff(u, var))
        except DifferentiationError:
            continue
        remainder = simplify(Mul(v, du))
        remainder_integral = _quiet_integrate(remainder, var, ctx, depth)
        if remainder_integral is None:
            continue
        return simplify(Sub(Mul(u, v), remainder_integral))
    return None


def _integrate_core(expr: Expr, var: str, ctx: _Context, depth: int) -> Expr:
    if not depends_on(expr, var):
        return simplify(Mul(expr, Symbol(var)))

    if isinstance(expr, Add):
        return _sum([_integrate(term, var, ctx, depth + 1) for term in _flatten_add(expr)])

    if isinstance(expr, Mul):
        factors = _flatten_mul(expr)
        constants = [factor for factor in factors if not depends_on(factor, var)]
        dependent = [factor for factor in factors if depends_on(factor, var)]
        if constants:
            coefficient = _product(constants)
            rest = _product(dependent)
            inner = _integrate(rest, var, ctx, depth + 1)
            return simplify(Mul(coefficient, inner))

    table = _try_table(expr, var)
    if table is not None:
        return table

    radical = _try_quadratic_radical(expr, var)
    if radical is not None:
        return radical

    rational = as_rational(expr, var)
    if rational is not None:
        try:
            return integrate_rational(expr, var)
        except CannotIntegrate:
            pass

    trig_power = _try_trig_power(expr, var)
    if trig_power is not None:
        return trig_power

    exp_trig = _try_exp_trig(expr, var)
    if exp_trig is not None:
        return exp_trig

    substitution = _try_substitution(expr, var, ctx, depth)
    if substitution is not None:
        return substitution

    by_parts = _try_by_parts(expr, var, ctx, depth)
    if by_parts is not None:
        return by_parts

    expanded = expand(expr)
    if expanded != expr:
        expanded_result = _quiet_integrate(expanded, var, ctx, depth)
        if expanded_result is not None:
            return expanded_result

    raise CannotIntegrate("no supported integration rule applies")


def _integrate(expr: Expr, var: str, ctx: _Context, depth: int) -> Expr:
    expr = simplify(expr)
    if depth > ctx.max_depth:
        raise CannotIntegrate("integration recursion depth limit exceeded")
    key = (var, expr)
    if key in ctx.active:
        raise CannotIntegrate("integration would recurse without progress")
    ctx.active.add(key)
    try:
        return _integrate_core(expr, var, ctx, depth)
    finally:
        ctx.active.discard(key)


def integrate(expr: Expr, var: str | Symbol = "x") -> Expr:
    """Return a symbolic antiderivative of ``expr`` with respect to ``var``.

    The integration constant is omitted.  Raises ``IntegrationError`` with an
    explicit message when no supported rule can produce an antiderivative.
    """
    validate_expr(expr)
    name = var_name(var)
    simplified = simplify(expr)
    ctx = _Context()
    try:
        result = _integrate(simplified, name, ctx, 0)
    except CannotIntegrate as exc:
        reason = str(exc) if str(exc) else "no supported rule applies"
        raise IntegrationError(
            f"Cannot find a supported symbolic antiderivative for {to_string(simplified)} "
            f"with respect to {name}: {reason}"
        ) from exc
    return simplify(result)
