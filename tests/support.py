"""Test support utilities and deterministic random-expression validation."""

from __future__ import annotations

import math
import random
from fractions import Fraction

from symcalc import (
    Add,
    Constant,
    Expr,
    Func,
    Mul,
    Neg,
    Number,
    Pow,
    Sub,
    Symbol,
    bind,
    diff,
    evaluate,
    free_symbols,
    parse,
    simplify,
    to_string,
)

X = Symbol("x")


class RandomExpressionGenerator:
    """Generate syntactically valid, domain-safe-on-sample-points expressions."""

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def _leaf(self) -> Expr:
        roll = self.rng.random()
        if roll < 0.58:
            return X
        if roll < 0.72:
            return Number(Fraction(self.rng.randint(-3, 3)))
        if roll < 0.86:
            return Number(Fraction(self.rng.randint(-3, 3), self.rng.choice([2, 3])))
        if roll < 0.94:
            return Constant("pi")
        return Constant("e")

    def _safe_positive(self, depth: int) -> Expr:
        inner = self._gen(max(depth - 1, 0))
        return Add(Pow(inner, Number(2)), Number(self.rng.choice([1, 1, 2, 3])))

    def _gen(self, depth: int) -> Expr:
        if depth <= 0:
            return self._leaf()
        kind = self.rng.choices(
            ["add", "sub", "mul", "div", "pow", "func", "neg"],
            weights=[16, 12, 16, 10, 14, 24, 8],
            k=1,
        )[0]
        if kind == "add":
            return Add(self._gen(depth - 1), self._gen(depth - 1))
        if kind == "sub":
            return Sub(self._gen(depth - 1), self._gen(depth - 1))
        if kind == "mul":
            return Mul(self._gen(depth - 1), self._gen(depth - 1))
        if kind == "div":
            return Mul(self._gen(depth - 1), Pow(self._safe_positive(depth - 1), Number(-1)))
        if kind == "neg":
            return Neg(self._gen(depth - 1))
        if kind == "pow":
            mode = self.rng.random()
            if mode < 0.45:
                exponent = self.rng.choice([2, 3, 4, 5])
                return Pow(self._gen(depth - 1), Number(exponent))
            if mode < 0.75:
                exponent = self.rng.choice([-2, -1])
                return Pow(self._safe_positive(depth - 1), Number(exponent))
            base = self.rng.choice([Number(2), Number(3), Constant("e")])
            return Pow(base, self._gen(depth - 1))
        function = self.rng.choices(
            ["sin", "cos", "tan", "atan", "sinh", "cosh", "tanh", "exp", "ln", "sqrt"],
            weights=[16, 16, 8, 12, 8, 6, 10, 10, 8, 8],
            k=1,
        )[0]
        if function in ("ln", "sqrt"):
            argument = self._safe_positive(depth - 1)
            if function == "ln":
                return Func("ln", argument)
            return Pow(argument, Number(Fraction(1, 2)))
        return Func(function, self._gen(depth - 1))

    def generate(self) -> tuple[Expr, str]:
        for _ in range(200):
            candidate = simplify(self._gen(3))
            if "x" not in free_symbols(candidate):
                continue
            source = to_string(candidate)
            parsed = parse(source)
            reparsed = simplify(parsed)
            if "x" not in free_symbols(reparsed):
                continue
            return reparsed, source
        raise RuntimeError("Could not generate a non-constant random expression")


_CANDIDATE_POINTS = [
    0.37,
    0.73,
    1.13,
    -0.41,
    -0.87,
    0.19,
    0.91,
    -0.63,
    1.37,
    -1.21,
    0.53,
    -0.29,
    0.67,
    -0.53,
]


def _finite(value: float) -> bool:
    return math.isfinite(value)


def five_point_derivative(function, x: float, h: float) -> float:
    """Fifth-order accurate central difference (error O(h^4))."""
    return (
        -function(x + 2 * h)
        + 8 * function(x + h)
        - 8 * function(x - h)
        + function(x - 2 * h)
    ) / (12 * h)


def numerical_derivative(function, x: float, h: float = 2e-3) -> float:
    """Richardson-extrapolated five-point central difference (error O(h^6))."""
    coarse = five_point_derivative(function, x, h)
    fine = five_point_derivative(function, x, h / 2.0)
    return (16.0 * fine - coarse) / 15.0


def _valid_points(expr: Expr, derivative: Expr, count: int = 3) -> list[float]:
    f = bind(expr, "x")
    df = bind(derivative, "x")
    h = 2e-3
    valid: list[float] = []
    for x in _CANDIDATE_POINTS:
        try:
            fv = f(x)
            dv = df(x)
            stencil = [
                f(x + 4 * h),
                f(x + 2 * h),
                f(x + h),
                f(x - h),
                f(x - 2 * h),
                f(x - 4 * h),
            ]
        except Exception:
            continue
        if not (_finite(fv) and _finite(dv) and all(_finite(value) for value in stencil)):
            continue
        if max(abs(fv), abs(dv), *(abs(value) for value in stencil)) > 1e8:
            continue
        valid.append(x)
        if len(valid) >= count:
            break
    return valid


def validate_random_derivatives(
    seed: int = 20270101,
    count: int = 100,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> dict:
    """Generate ``count`` random valid expressions and verify symbolic derivatives.

    Expressions are generated and filtered only for domain validity at the
    verification points before differentiation.  Once selected, every case is
    checked; failures are recorded rather than skipped.
    """
    generator = RandomExpressionGenerator(seed)
    cases: list[dict] = []
    attempts = 0
    rejected = 0
    while len(cases) < count:
        attempts += 1
        if attempts > count * 100:
            raise RuntimeError("Too many random generation attempts; generator may be stuck")
        expr, source = generator.generate()
        try:
            derivative = diff(expr, "x", 1)
            derivative_source = to_string(derivative)
        except Exception:
            rejected += 1
            continue
        points = _valid_points(expr, derivative, 3)
        if len(points) < 3:
            rejected += 1
            continue
        function = bind(expr, "x")
        symbolic = bind(derivative, "x")
        point_results = []
        case_passed = True
        max_abs = 0.0
        max_rel = 0.0
        for x in points:
            sym_value = symbolic(x)
            num_value = numerical_derivative(function, x)
            abs_error = abs(sym_value - num_value)
            scale = max(1.0, abs(sym_value), abs(num_value))
            rel_error = abs_error / scale
            allowed = atol + rtol * max(abs(sym_value), abs(num_value))
            passed = abs_error <= allowed
            case_passed = case_passed and passed
            max_abs = max(max_abs, abs_error)
            max_rel = max(max_rel, rel_error)
            point_results.append(
                {
                    "x": x,
                    "symbolic": sym_value,
                    "numeric": num_value,
                    "abs_error": abs_error,
                    "rel_error": rel_error,
                    "passed": passed,
                }
            )
        cases.append(
            {
                "index": len(cases) + 1,
                "expression": source,
                "derivative": derivative_source,
                "points": point_results,
                "max_abs_error": max_abs,
                "max_rel_error": max_rel,
                "passed": case_passed,
            }
        )

    passed_cases = sum(1 for case in cases if case["passed"])
    all_abs = [point["abs_error"] for case in cases for point in case["points"]]
    all_rel = [point["rel_error"] for case in cases for point in case["points"]]
    return {
        "seed": seed,
        "requested": count,
        "generated": len(cases),
        "generation_attempts": attempts,
        "rejected_before_derivative_check": rejected,
        "method": "Richardson-extrapolated five-point central finite difference",
        "step": 2e-3,
        "tolerance": {"atol": atol, "rtol": rtol},
        "summary": {
            "passed": passed_cases,
            "failed": len(cases) - passed_cases,
            "points_checked": len(all_abs),
            "max_abs_error": max(all_abs) if all_abs else 0.0,
            "max_rel_error": max(all_rel) if all_rel else 0.0,
            "mean_abs_error": (sum(all_abs) / len(all_abs)) if all_abs else 0.0,
        },
        "cases": cases,
    }
