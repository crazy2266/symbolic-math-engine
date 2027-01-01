"""Exact rational-function integration via polynomial arithmetic.

This module integrates rational functions P(x)/Q(x) with rational
coefficients using polynomial division, square-free factorization,
rational-root extraction, quartic-to-quadratic factorization over Q and
partial fractions.  Denominators that leave an irreducible factor of degree
three or higher after these steps raise ``CannotIntegrate`` so callers can
try other integration strategies or report an explicit limitation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from .ast import (
    Add,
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
    var_name,
)
from .simplify import simplify


class CannotIntegrate(Exception):
    """Internal signal that a strategy cannot produce an antiderivative."""


def _lcm(first: int, second: int) -> int:
    return abs(first * second) // math.gcd(first, second)


def _divisors(value: int) -> list[int]:
    value = abs(value)
    if value == 0:
        return []
    small: list[int] = []
    large: list[int] = []
    limit = math.isqrt(value)
    for divisor in range(1, limit + 1):
        if value % divisor == 0:
            small.append(divisor)
            other = value // divisor
            if other != divisor:
                large.append(other)
    return small + large[::-1]


def _rational_sqrt(value: Fraction) -> Fraction | None:
    if value < 0:
        return None
    numerator = math.isqrt(value.numerator)
    denominator = math.isqrt(value.denominator)
    if numerator * numerator == value.numerator and denominator * denominator == value.denominator:
        return Fraction(numerator, denominator)
    return None


@dataclass(frozen=True, slots=True)
class Poly:
    """Univariate polynomial with exact rational coefficients (ascending order)."""

    coeffs: tuple[Fraction, ...] = ()

    def __post_init__(self) -> None:
        converted = tuple(Fraction(coefficient) for coefficient in self.coeffs)
        end = len(converted)
        while end > 0 and converted[end - 1] == 0:
            end -= 1
        object.__setattr__(self, "coeffs", converted[:end])

    @classmethod
    def constant(cls, value: Fraction | int) -> "Poly":
        fraction = Fraction(value)
        return cls(()) if fraction == 0 else cls((fraction,))

    @classmethod
    def x(cls) -> "Poly":
        return cls((Fraction(0), Fraction(1)))

    @classmethod
    def from_coeffs(cls, coeffs: list[Fraction] | tuple[Fraction, ...]) -> "Poly":
        return cls(tuple(coeffs))

    @property
    def degree(self) -> int:
        return len(self.coeffs) - 1

    @property
    def is_zero(self) -> bool:
        return not self.coeffs

    @property
    def lead(self) -> Fraction:
        return self.coeffs[-1] if self.coeffs else Fraction(0)

    def coeff_at(self, index: int) -> Fraction:
        return self.coeffs[index] if 0 <= index < len(self.coeffs) else Fraction(0)

    def __neg__(self) -> "Poly":
        return Poly(tuple(-coefficient for coefficient in self.coeffs))

    def __add__(self, other: "Poly") -> "Poly":
        size = max(len(self.coeffs), len(other.coeffs))
        return Poly(tuple(self.coeff_at(index) + other.coeff_at(index) for index in range(size)))

    def __sub__(self, other: "Poly") -> "Poly":
        return self + (-other)

    def __mul__(self, other: "Poly") -> "Poly":
        if self.is_zero or other.is_zero:
            return Poly(())
        result = [Fraction(0)] * (len(self.coeffs) + len(other.coeffs) - 1)
        for i, first in enumerate(self.coeffs):
            if first == 0:
                continue
            for j, second in enumerate(other.coeffs):
                if second != 0:
                    result[i + j] += first * second
        return Poly(tuple(result))

    def scale(self, factor: Fraction | int) -> "Poly":
        fraction = Fraction(factor)
        if fraction == 0 or self.is_zero:
            return Poly(())
        return Poly(tuple(coefficient * fraction for coefficient in self.coeffs))

    def pow_int(self, exponent: int) -> "Poly":
        if exponent < 0:
            raise ValueError("Polynomial exponent must be non-negative")
        result = Poly.constant(1)
        base = self
        power = exponent
        while power:
            if power & 1:
                result = result * base
            power >>= 1
            if power:
                base = base * base
        return result

    def derivative(self) -> "Poly":
        if self.degree <= 0:
            return Poly(())
        return Poly(tuple(self.coeffs[index] * index for index in range(1, len(self.coeffs))))

    def evaluate(self, value: Fraction) -> Fraction:
        result = Fraction(0)
        for coefficient in reversed(self.coeffs):
            result = result * value + coefficient
        return result

    def divmod(self, other: "Poly") -> tuple["Poly", "Poly"]:
        if other.is_zero:
            raise ZeroDivisionError("Polynomial division by zero")
        if self.degree < other.degree:
            return Poly(()), self
        remainder = list(self.coeffs)
        quotient = [Fraction(0)] * (self.degree - other.degree + 1)
        while True:
            while remainder and remainder[-1] == 0:
                remainder.pop()
            if len(remainder) < len(other.coeffs):
                break
            shift = len(remainder) - len(other.coeffs)
            factor = remainder[-1] / other.coeffs[-1]
            quotient[shift] += factor
            for index, coefficient in enumerate(other.coeffs):
                remainder[shift + index] -= factor * coefficient
        return Poly(tuple(quotient)), Poly(tuple(remainder))

    def exact_div(self, other: "Poly") -> "Poly":
        quotient, remainder = self.divmod(other)
        if not remainder.is_zero:
            raise ArithmeticError("Polynomial division was not exact")
        return quotient

    def monic(self) -> "Poly":
        if self.is_zero:
            return self
        return self.scale(Fraction(1) / self.lead)

    def gcd(self, other: "Poly") -> "Poly":
        first, second = self, other
        while not second.is_zero:
            _, remainder = first.divmod(second)
            first, second = second, remainder
        return first.monic() if not first.is_zero else Poly(())

    def to_expr(self, var: str) -> Expr:
        symbol = Symbol(var)
        terms: list[Expr] = []
        for degree, coefficient in enumerate(self.coeffs):
            if coefficient == 0:
                continue
            if degree == 0:
                term: Expr = Number(coefficient)
            elif degree == 1:
                term = symbol if coefficient == 1 else Mul(Number(coefficient), symbol)
            else:
                power = Pow(symbol, Number(degree))
                term = power if coefficient == 1 else Mul(Number(coefficient), power)
            terms.append(term)
        if not terms:
            return Number(0)
        result = terms[0]
        for term in terms[1:]:
            result = Add(result, term)
        return simplify(result)


def _constant_fraction(expr: Expr) -> Fraction | None:
    simplified = simplify(expr)
    if isinstance(simplified, Number):
        return simplified.value
    return None


def as_poly(expr: Expr, var: str) -> Poly | None:
    """Convert ``expr`` to a polynomial in ``var`` with rational coefficients."""
    if not depends_on(expr, var):
        value = _constant_fraction(expr)
        return None if value is None else Poly.constant(value)
    if isinstance(expr, Symbol):
        return Poly.x()
    if isinstance(expr, Neg):
        inner = as_poly(expr.operand, var)
        return None if inner is None else -inner
    if isinstance(expr, Add):
        left = as_poly(expr.left, var)
        right = as_poly(expr.right, var)
        return None if left is None or right is None else left + right
    if isinstance(expr, Sub):
        left = as_poly(expr.left, var)
        right = as_poly(expr.right, var)
        return None if left is None or right is None else left - right
    if isinstance(expr, Mul):
        left = as_poly(expr.left, var)
        right = as_poly(expr.right, var)
        return None if left is None or right is None else left * right
    if isinstance(expr, Div):
        numerator = as_poly(expr.numerator, var)
        denominator = as_poly(expr.denominator, var)
        if numerator is None or denominator is None or denominator.degree != 0:
            return None
        return numerator.scale(Fraction(1) / denominator.lead)
    if isinstance(expr, Pow):
        base = as_poly(expr.base, var)
        if base is None:
            return None
        exponent = simplify(expr.exponent)
        if not isinstance(exponent, Number) or exponent.value.denominator != 1 or exponent.value < 0:
            return None
        if exponent.value > 64:
            return None
        return base.pow_int(exponent.value.numerator)
    return None


def as_rational(expr: Expr, var: str) -> tuple[Poly, Poly] | None:
    """Convert ``expr`` to (numerator, denominator) polynomials over Q."""

    def convert(node: Expr) -> tuple[Poly, Poly] | None:
        if not depends_on(node, var):
            value = _constant_fraction(node)
            if value is None:
                return None
            return Poly.constant(value), Poly.constant(1)
        if isinstance(node, Symbol):
            return Poly.x(), Poly.constant(1)
        if isinstance(node, Neg):
            inner = convert(node.operand)
            return None if inner is None else (-inner[0], inner[1])
        if isinstance(node, Add):
            left = convert(node.left)
            right = convert(node.right)
            if left is None or right is None:
                return None
            return left[0] * right[1] + right[0] * left[1], left[1] * right[1]
        if isinstance(node, Sub):
            left = convert(node.left)
            right = convert(node.right)
            if left is None or right is None:
                return None
            return left[0] * right[1] - right[0] * left[1], left[1] * right[1]
        if isinstance(node, Mul):
            left = convert(node.left)
            right = convert(node.right)
            if left is None or right is None:
                return None
            return left[0] * right[0], left[1] * right[1]
        if isinstance(node, Div):
            numerator = convert(node.numerator)
            denominator = convert(node.denominator)
            if numerator is None or denominator is None or denominator[0].is_zero:
                return None
            return numerator[0] * denominator[1], numerator[1] * denominator[0]
        if isinstance(node, Pow):
            base = convert(node.base)
            if base is None:
                return None
            exponent = simplify(node.exponent)
            if not isinstance(exponent, Number) or exponent.value.denominator != 1:
                return None
            power = exponent.value.numerator
            if abs(power) > 32:
                return None
            if power >= 0:
                return base[0].pow_int(power), base[1].pow_int(power)
            return base[1].pow_int(-power), base[0].pow_int(-power)
        return None

    result = convert(expr)
    if result is None:
        return None
    numerator, denominator = result
    if denominator.is_zero:
        return None
    if numerator.is_zero:
        return Poly(()), Poly.constant(1)
    common = numerator.gcd(denominator)
    if common.degree > 0:
        numerator = numerator.exact_div(common)
        denominator = denominator.exact_div(common)
    return numerator, denominator


def _primitive_integer_coeffs(poly: Poly) -> list[int]:
    lcm_denominator = 1
    for coefficient in poly.coeffs:
        lcm_denominator = _lcm(lcm_denominator, coefficient.denominator)
    integers = [int(coefficient * lcm_denominator) for coefficient in poly.coeffs]
    common = 0
    for value in integers:
        common = math.gcd(common, abs(value))
    if common > 1:
        integers = [value // common for value in integers]
    return integers


def _extract_rational_roots(poly: Poly) -> tuple[list[Fraction], Poly]:
    roots: list[Fraction] = []
    current = poly.monic()
    while current.degree > 0:
        if current.degree == 1:
            root = -current.coeffs[0] / current.coeffs[1]
        elif current.coeffs[0] == 0:
            root = Fraction(0)
        else:
            integers = _primitive_integer_coeffs(current)
            constant = integers[0]
            leading = integers[-1]
            root = None
            for numerator in _divisors(constant):
                if root is not None:
                    break
                for denominator in _divisors(leading):
                    if math.gcd(numerator, denominator) != 1:
                        continue
                    for sign in (1, -1):
                        candidate = Fraction(sign * numerator, denominator)
                        if current.evaluate(candidate) == 0:
                            root = candidate
                            break
                    if root is not None:
                        break
            if root is None:
                break
        roots.append(root)
        current = current.exact_div(Poly((-root, Fraction(1))))
    return roots, current


def _split_quadratic(poly: Poly) -> list[Poly]:
    """Split a monic quadratic over Q if its discriminant is a rational square."""
    c0, c1, c2 = poly.coeffs
    discriminant = c1 * c1 - 4 * c2 * c0
    root = _rational_sqrt(discriminant)
    if root is None:
        return [poly]
    first = (-c1 + root) / (2 * c2)
    second = (-c1 - root) / (2 * c2)
    return [Poly((-first, Fraction(1))), Poly((-second, Fraction(1)))]


def _factor_quartic_into_quadratics(poly: Poly) -> tuple[Poly, Poly] | None:
    """Factor a monic square-free quartic over Q into two quadratics, if possible."""
    d, c, b, a, _ = poly.coeffs  # x^4 + a x^3 + b x^2 + c x + d
    resolvent = Poly(
        (
            4 * d * b - d * a * a - c * c,
            a * c - 4 * d,
            -b,
            Fraction(1),
        )
    )
    roots, _ = _extract_rational_roots(resolvent)
    for u in roots:
        pr = b - u
        sqrt_dp = _rational_sqrt(a * a - 4 * pr)
        sqrt_dq = _rational_sqrt(u * u - 4 * d)
        if sqrt_dp is None or sqrt_dq is None:
            continue
        p = (a + sqrt_dp) / 2
        r = (a - sqrt_dp) / 2
        q = (u + sqrt_dq) / 2
        s = (u - sqrt_dq) / 2
        pairings = [
            (Poly((q, p, Fraction(1))), Poly((s, r, Fraction(1))), p * s + q * r),
            (Poly((s, p, Fraction(1))), Poly((q, r, Fraction(1))), p * q + s * r),
        ]
        for first, second, linear_coefficient in pairings:
            if linear_coefficient == c and first * second == poly:
                return first, second
    return None


def _factor_squarefree(poly: Poly) -> list[Poly]:
    roots, remaining = _extract_rational_roots(poly)
    factors = [Poly((-root, Fraction(1))) for root in roots]
    degree = remaining.degree
    if degree <= 0:
        return factors
    if degree == 1:
        root = -remaining.coeffs[0] / remaining.coeffs[1]
        factors.append(Poly((-root, Fraction(1))))
        return factors
    if degree == 2:
        factors.extend(_split_quadratic(remaining))
        return factors
    if degree == 3:
        raise CannotIntegrate(
            "denominator has an irreducible cubic factor over the rationals; "
            "this rational integral is not supported"
        )
    if degree == 4:
        split = _factor_quartic_into_quadratics(remaining)
        if split is None:
            raise CannotIntegrate(
                "denominator has an irreducible quartic factor over the rationals; "
                "this rational integral is not supported"
            )
        for quadratic in split:
            factors.extend(_split_quadratic(quadratic))
        return factors
    raise CannotIntegrate(
        f"denominator has an unfactored degree-{degree} factor; "
        "this rational integral is not supported"
    )


def _factor_denominator(poly: Poly) -> list[tuple[Poly, int]]:
    monic = poly.monic()
    derivative = monic.derivative()
    repeated = monic.gcd(derivative)
    squarefree_part = monic.exact_div(repeated)
    factors: dict[Poly, int] = {}
    multiplicity = 1
    while squarefree_part.degree > 0:
        common = squarefree_part.gcd(repeated)
        group = squarefree_part.exact_div(common)
        if group.degree > 0:
            for factor in _factor_squarefree(group.monic()):
                factors[factor] = factors.get(factor, 0) + multiplicity
        squarefree_part = common
        repeated = repeated.exact_div(common)
        multiplicity += 1
    return sorted(factors.items(), key=lambda item: (item[0].degree, item[0].coeffs))


def _solve_linear_system(matrix: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction]:
    size = len(rhs)
    augmented = [list(matrix[row]) + [rhs[row]] for row in range(size)]
    for column in range(size):
        pivot = None
        for row in range(column, size):
            if augmented[row][column] != 0:
                pivot = row
                break
        if pivot is None:
            raise CannotIntegrate("singular linear system in partial fraction decomposition")
        if pivot != column:
            augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        pivot_value = augmented[column][column]
        augmented[column] = [value / pivot_value for value in augmented[column]]
        for row in range(size):
            if row != column and augmented[row][column] != 0:
                factor = augmented[row][column]
                augmented[row] = [
                    augmented[row][index] - factor * augmented[column][index]
                    for index in range(size + 1)
                ]
    return [augmented[row][size] for row in range(size)]


def _partial_fractions(
    numerator: Poly,
    denominator: Poly,
    factors: list[tuple[Poly, int]],
) -> list[tuple[Poly, int, Poly]]:
    size = denominator.degree
    if size == 0:
        return []
    matrix = [[Fraction(0)] * size for _ in range(size)]
    layout: list[tuple[int, int, int]] = []
    column = 0
    x_poly = Poly.x()
    for factor_index, (factor, multiplicity) in enumerate(factors):
        factor_degree = factor.degree
        for power in range(1, multiplicity + 1):
            quotient = denominator.exact_div(factor.pow_int(power))
            for numerator_power in range(factor_degree):
                basis = quotient if numerator_power == 0 else quotient * x_poly.pow_int(numerator_power)
                for row in range(size):
                    matrix[row][column] = basis.coeff_at(row)
                layout.append((factor_index, power, numerator_power))
                column += 1
    if column != size:
        raise CannotIntegrate("denominator factorization is inconsistent")
    rhs = [numerator.coeff_at(row) for row in range(size)]
    solution = _solve_linear_system(matrix, rhs)
    grouped: dict[tuple[int, int], list[Fraction]] = {}
    for (factor_index, power, numerator_power), value in zip(layout, solution):
        factor_degree = factors[factor_index][0].degree
        grouped.setdefault((factor_index, power), [Fraction(0)] * factor_degree)
        grouped[(factor_index, power)][numerator_power] = value
    terms: list[tuple[Poly, int, Poly]] = []
    for factor_index, (factor, multiplicity) in enumerate(factors):
        for power in range(1, multiplicity + 1):
            coefficients = grouped.get((factor_index, power))
            if coefficients is None:
                continue
            numerator_poly = Poly.from_coeffs(coefficients)
            if not numerator_poly.is_zero:
                terms.append((factor, power, numerator_poly))
    return terms


def _integrate_polynomial(poly: Poly, var: str) -> Expr:
    if poly.is_zero:
        return Number(0)
    symbol = Symbol(var)
    terms: list[Expr] = []
    for degree, coefficient in enumerate(poly.coeffs):
        if coefficient == 0:
            continue
        if degree == 0:
            terms.append(simplify(Mul(Number(coefficient), symbol)))
        else:
            terms.append(
                simplify(
                    Mul(
                        Number(coefficient / (degree + 1)),
                        Pow(symbol, Number(degree + 1)),
                    )
                )
            )
    result = terms[0]
    for term in terms[1:]:
        result = simplify(Add(result, term))
    return result


def _ln_abs(expr: Expr) -> Expr:
    return simplify(Func("ln", Func("abs", expr)))


def _integrate_linear_factor(root: Fraction, power: int, coefficient: Fraction, var: str) -> Expr:
    symbol = Symbol(var)
    base = simplify(Sub(symbol, Number(root)))
    if power == 1:
        return simplify(Mul(Number(coefficient), _ln_abs(base)))
    factor = coefficient / (1 - power)
    return simplify(Mul(Number(factor), Pow(base, Number(1 - power))))


def _quadratic_reduction(b: Fraction, c: Fraction, power: int, var: str, f_expr: Expr) -> Expr:
    """Return integral dx / (x^2 + b x + c)^power for an irreducible quadratic."""
    symbol = Symbol(var)
    discriminant = 4 * c - b * b
    inverse_sqrt = simplify(Pow(Number(discriminant), Number(Fraction(-1, 2))))
    u = simplify(Add(symbol, Number(b / 2)))
    linear = simplify(Add(Mul(Number(2), symbol), Number(b)))
    argument = simplify(Mul(linear, inverse_sqrt))
    current = simplify(Mul(Mul(Number(2), inverse_sqrt), Func("atan", argument)))
    for order in range(2, power + 1):
        first = simplify(Div(u, Pow(f_expr, Number(order - 1))))
        inner = simplify(Add(first, Mul(Number(2 * order - 3), current)))
        factor = Number(Fraction(2, order - 1) / discriminant)
        current = simplify(Mul(factor, inner))
    return current


def _integrate_quadratic_term(
    b: Fraction,
    c: Fraction,
    power: int,
    numerator_linear: Fraction,
    numerator_constant: Fraction,
    var: str,
    f_expr: Expr,
) -> Expr:
    alpha = numerator_linear / 2
    beta = numerator_constant - alpha * b
    result: Expr = Number(0)
    if alpha != 0:
        if power == 1:
            alpha_part = simplify(Mul(Number(alpha), Func("ln", f_expr)))
        else:
            alpha_part = simplify(
                Mul(Number(alpha / (1 - power)), Pow(f_expr, Number(1 - power)))
            )
        result = simplify(Add(result, alpha_part))
    if beta != 0:
        reduction = _quadratic_reduction(b, c, power, var, f_expr)
        result = simplify(Add(result, simplify(Mul(Number(beta), reduction))))
    return result


def integrate_rational(expr: Expr, var: str | Symbol = "x") -> Expr:
    """Integrate a rational function with exact rational coefficients."""
    name = var_name(var)
    rational = as_rational(expr, name)
    if rational is None:
        raise CannotIntegrate("expression is not a rational function with rational coefficients")
    numerator, denominator = rational
    if numerator.is_zero:
        return Number(0)
    if denominator.degree == 0:
        return _integrate_polynomial(numerator.scale(Fraction(1) / denominator.lead), name)

    lead = denominator.lead
    numerator = numerator.scale(Fraction(1) / lead)
    denominator = denominator.monic()
    quotient, remainder = numerator.divmod(denominator)
    result: Expr = Number(0)
    if quotient.degree >= 0:
        result = _integrate_polynomial(quotient, name)
    if remainder.is_zero:
        return simplify(result)

    factors = _factor_denominator(denominator)
    for factor, power, part_numerator in _partial_fractions(remainder, denominator, factors):
        if factor.degree == 1:
            root = -factor.coeffs[0]
            coefficient = part_numerator.coeff_at(0)
            term = _integrate_linear_factor(root, power, coefficient, name)
        elif factor.degree == 2:
            b = factor.coeffs[1]
            c = factor.coeffs[0]
            f_expr = factor.to_expr(name)
            term = _integrate_quadratic_term(
                b,
                c,
                power,
                part_numerator.coeff_at(1),
                part_numerator.coeff_at(0),
                name,
                f_expr,
            )
        else:
            raise CannotIntegrate(
                f"partial fraction with irreducible factor of degree {factor.degree} is not supported"
            )
        result = simplify(Add(result, term))
    return simplify(result)
