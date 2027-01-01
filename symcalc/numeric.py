"""Adaptive Simpson quadrature for numerical definite integrals."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from .ast import Expr, Symbol, validate_expr, var_name
from .errors import NumericalIntegrationError
from .eval import bind


@dataclass(frozen=True, slots=True)
class QuadratureResult:
    """Value and diagnostics returned by :func:`quadrature`."""

    value: float
    estimated_error: float
    evaluations: int
    max_depth_used: int
    converged: bool = True


def _validate_parameters(a: object, b: object, tol: object, max_depth: object, max_evaluations: object) -> tuple[float, float, float, int, int]:
    try:
        left = float(a)  # type: ignore[arg-type]
        right = float(b)  # type: ignore[arg-type]
        tolerance = float(tol)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError("Bounds and tolerance must be real numbers") from exc
    if not math.isfinite(left) or not math.isfinite(right):
        raise ValueError("Integration bounds must be finite")
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("Tolerance must be a finite positive number")
    if isinstance(max_depth, bool) or not isinstance(max_depth, int):
        raise TypeError("max_depth must be an integer")
    if not 1 <= max_depth <= 60:
        raise ValueError("max_depth must be between 1 and 60")
    if isinstance(max_evaluations, bool) or not isinstance(max_evaluations, int):
        raise TypeError("max_evaluations must be an integer")
    if max_evaluations < 5:
        raise ValueError("max_evaluations must be at least 5")
    return left, right, tolerance, max_depth, max_evaluations


def quadrature(
    f: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-10,
    max_depth: int = 20,
    max_evaluations: int = 200_000,
) -> QuadratureResult:
    """Integrate ``f`` on ``[a, b]`` with adaptive Simpson quadrature.

    Raises :class:`NumericalIntegrationError` instead of silently returning a
    result when the integrand cannot be evaluated, the evaluation budget is
    exhausted, or the requested tolerance is not reached within ``max_depth``.
    """
    if not callable(f):
        raise TypeError("f must be callable")
    left, right, tolerance, max_depth, max_evaluations = _validate_parameters(
        a, b, tol, max_depth, max_evaluations
    )
    if left == right:
        return QuadratureResult(0.0, 0.0, 0, 0)
    if left > right:
        inner = quadrature(f, right, left, tolerance, max_depth, max_evaluations)
        return QuadratureResult(
            -inner.value,
            inner.estimated_error,
            inner.evaluations,
            inner.max_depth_used,
            inner.converged,
        )

    evaluations = 0
    max_depth_used = 0

    def sample(x: float) -> float:
        nonlocal evaluations
        if evaluations >= max_evaluations:
            raise NumericalIntegrationError(
                f"Evaluation budget of {max_evaluations} samples exhausted before reaching tolerance {tolerance:g}"
            )
        evaluations += 1
        try:
            raw = f(x)
        except Exception as exc:  # noqa: BLE001 - wrapped with evaluation point
            raise NumericalIntegrationError(
                f"Integrand evaluation failed at x={x:.17g}: {exc}"
            ) from exc
        if isinstance(raw, complex):
            raise NumericalIntegrationError(
                f"Integrand returned a complex value at x={x:.17g}"
            )
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise NumericalIntegrationError(
                f"Integrand returned a non-numeric value at x={x:.17g}"
            ) from exc
        if not math.isfinite(value):
            raise NumericalIntegrationError(
                f"Integrand returned a non-finite value at x={x:.17g}"
            )
        return value

    def recurse(
        seg_a: float,
        seg_b: float,
        fa: float,
        fm: float,
        fb: float,
        whole: float,
        eps: float,
        depth: int,
    ) -> tuple[float, float]:
        nonlocal max_depth_used
        max_depth_used = max(max_depth_used, depth)
        midpoint = (seg_a + seg_b) / 2.0
        left_mid = (seg_a + midpoint) / 2.0
        right_mid = (midpoint + seg_b) / 2.0
        if left_mid == seg_a or left_mid == midpoint or right_mid == midpoint or right_mid == seg_b:
            raise NumericalIntegrationError(
                f"Interval [{seg_a:.17g}, {seg_b:.17g}] is too narrow for further subdivision in double precision"
            )
        flm = sample(left_mid)
        frm = sample(right_mid)
        left_simpson = (midpoint - seg_a) / 6.0 * (fa + 4.0 * flm + fm)
        right_simpson = (seg_b - midpoint) / 6.0 * (fm + 4.0 * frm + fb)
        delta = left_simpson + right_simpson - whole
        error_estimate = abs(delta) / 15.0
        if error_estimate <= eps:
            value = left_simpson + right_simpson + delta / 15.0
            return value, error_estimate
        if depth >= max_depth:
            raise NumericalIntegrationError(
                f"Adaptive Simpson did not converge within max_depth={max_depth}: "
                f"estimated error {error_estimate:.3e} exceeds local tolerance {eps:.3e} "
                f"on [{seg_a:.17g}, {seg_b:.17g}]"
            )
        left_value, left_error = recurse(
            seg_a, midpoint, fa, flm, fm, left_simpson, eps / 2.0, depth + 1
        )
        right_value, right_error = recurse(
            midpoint, seg_b, fm, frm, fb, right_simpson, eps / 2.0, depth + 1
        )
        return left_value + right_value, left_error + right_error

    fa = sample(left)
    fb = sample(right)
    midpoint = (left + right) / 2.0
    fm = sample(midpoint)
    whole = (right - left) / 6.0 * (fa + 4.0 * fm + fb)
    value, estimated_error = recurse(left, right, fa, fm, fb, whole, tolerance, 1)
    if not math.isfinite(value):
        raise NumericalIntegrationError("Adaptive Simpson produced a non-finite result")
    return QuadratureResult(
        value=value,
        estimated_error=estimated_error,
        evaluations=evaluations,
        max_depth_used=max_depth_used,
        converged=True,
    )


def adaptive_simpson(
    f: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-10,
    max_depth: int = 20,
    max_evaluations: int = 200_000,
) -> float:
    """Return the adaptive Simpson estimate of ``integral_a^b f(x) dx``."""
    return quadrature(f, a, b, tol, max_depth, max_evaluations).value


def integrate_definite(
    expr: Expr,
    var: str | Symbol,
    a: float,
    b: float,
    tol: float = 1e-10,
    max_depth: int = 20,
    max_evaluations: int = 200_000,
) -> float:
    """Numerically integrate an AST expression on ``[a, b]`` with adaptive Simpson."""
    validate_expr(expr)
    name = var_name(var)
    function = bind(expr, name)
    return adaptive_simpson(function, a, b, tol, max_depth, max_evaluations)
