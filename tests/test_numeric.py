"""Adaptive Simpson numerical integration tests."""

from __future__ import annotations

import math
import unittest

from symcalc import (
    EvaluationError,
    NumericalIntegrationError,
    adaptive_simpson,
    integrate_definite,
    parse,
    quadrature,
)


class TestAdaptiveSimpson(unittest.TestCase):
    def test_known_integrals(self) -> None:
        cases = [
            (lambda x: x * x, 0.0, 1.0, 1.0 / 3.0),
            (lambda x: math.sin(x), 0.0, math.pi, 2.0),
            (lambda x: math.exp(x), 0.0, 1.0, math.e - 1.0),
            (lambda x: 1.0 / (1.0 + x * x), 0.0, 1.0, math.pi / 4.0),
            (lambda x: x**5, 0.0, 1.0, 1.0 / 6.0),
            (lambda x: math.exp(-x), 0.0, 1.0, 1.0 - math.exp(-1.0)),
            (lambda x: 5.0, 2.0, 5.0, 15.0),
            (lambda x: 0.0, -3.0, 7.0, 0.0),
        ]
        for function, a, b, expected in cases:
            with self.subTest(a=a, b=b):
                value = adaptive_simpson(function, a, b, tol=1e-12)
                self.assertAlmostEqual(value, expected, delta=1e-11)

    def test_special_integral_b_numerically(self) -> None:
        function = lambda x: math.sin(x) / (1.0 + math.cos(x) ** 2)
        result = quadrature(function, 0.0, math.pi / 2.0, tol=1e-12)
        self.assertAlmostEqual(result.value, math.pi / 4.0, delta=1e-11)
        self.assertLess(abs(result.value - math.pi / 4.0), 1e-11)
        self.assertLessEqual(result.estimated_error, 1e-12)
        self.assertGreater(result.evaluations, 5)
        self.assertGreaterEqual(result.max_depth_used, 2)
        self.assertTrue(result.converged)

        expression = parse("sin(x)/(1 + cos(x)^2)")
        ast_value = integrate_definite(expression, "x", 0.0, math.pi / 2.0, tol=1e-12)
        self.assertAlmostEqual(ast_value, math.pi / 4.0, delta=1e-11)

    def test_ast_definite_integral(self) -> None:
        self.assertAlmostEqual(
            integrate_definite(parse("x^2 + 1"), "x", 0.0, 2.0, tol=1e-12),
            14.0 / 3.0,
            places=11,
        )
        self.assertAlmostEqual(
            integrate_definite(parse("sin(x)"), "x", 0.0, math.pi, tol=1e-12),
            2.0,
            places=11,
        )
        with self.assertRaises(EvaluationError):
            integrate_definite(parse("x + y"), "x", 0.0, 1.0)
        with self.assertRaises(TypeError):
            integrate_definite("x^2", "x", 0.0, 1.0)  # type: ignore[arg-type]

    def test_reversed_and_equal_limits(self) -> None:
        forward = quadrature(lambda x: x * x, 0.0, 2.0, tol=1e-12)
        backward = quadrature(lambda x: x * x, 2.0, 0.0, tol=1e-12)
        self.assertAlmostEqual(forward.value, 8.0 / 3.0, places=11)
        self.assertAlmostEqual(backward.value, -forward.value, places=12)
        self.assertEqual(forward.evaluations, backward.evaluations)
        self.assertGreaterEqual(backward.estimated_error, 0.0)

        called = {"count": 0}

        def raising(x: float) -> float:
            called["count"] += 1
            raise AssertionError("should not be called")

        result = quadrature(raising, 2.0, 2.0)
        self.assertEqual(result.value, 0.0)
        self.assertEqual(result.estimated_error, 0.0)
        self.assertEqual(result.evaluations, 0)
        self.assertEqual(result.max_depth_used, 0)
        self.assertEqual(called["count"], 0)

    def test_constant_function_uses_minimal_work(self) -> None:
        result = quadrature(lambda x: 3.0, -1.0, 4.0, tol=1e-12)
        self.assertEqual(result.value, 15.0)
        self.assertEqual(result.estimated_error, 0.0)
        self.assertEqual(result.evaluations, 5)
        self.assertEqual(result.max_depth_used, 1)

    def test_tolerance_refinement(self) -> None:
        function = lambda x: math.exp(-100.0 * (x - 0.3) ** 2)
        loose = quadrature(function, 0.0, 1.0, tol=1e-6)
        tight = quadrature(function, 0.0, 1.0, tol=1e-12)
        self.assertLess(abs(loose.value - tight.value), 1e-6)
        self.assertLessEqual(loose.estimated_error, 1e-6)
        self.assertLessEqual(tight.estimated_error, 1e-12)
        self.assertGreaterEqual(tight.evaluations, loose.evaluations)

    def test_failure_to_converge_raises(self) -> None:
        function = lambda x: math.sin(30.0 * x)
        with self.assertRaises(NumericalIntegrationError) as context:
            quadrature(function, 0.0, 1.0, tol=1e-12, max_depth=1)
        self.assertIn("did not converge", str(context.exception))
        with self.assertRaises(NumericalIntegrationError) as context:
            quadrature(function, 0.0, 1.0, tol=1e-12, max_depth=20, max_evaluations=5)
        self.assertIn("budget", str(context.exception))

    def test_bad_integrands_raise(self) -> None:
        with self.assertRaises(NumericalIntegrationError) as context:
            adaptive_simpson(lambda x: 1.0 / math.sqrt(x), 0.0, 1.0)
        self.assertIn("at x=0", str(context.exception))

        with self.assertRaises(NumericalIntegrationError):
            adaptive_simpson(lambda x: 1.0 / (x - 0.5), 0.0, 1.0)
        with self.assertRaises(NumericalIntegrationError):
            adaptive_simpson(lambda x: math.nan, 0.0, 1.0)
        with self.assertRaises(NumericalIntegrationError):
            adaptive_simpson(lambda x: math.inf, 0.0, 1.0)
        with self.assertRaises(NumericalIntegrationError):
            adaptive_simpson(lambda x: 1j, 0.0, 1.0)  # type: ignore[return-value]
        with self.assertRaises(NumericalIntegrationError):
            adaptive_simpson(lambda x: "abc", 0.0, 1.0)  # type: ignore[return-value]
        with self.assertRaises(NumericalIntegrationError):
            adaptive_simpson(lambda x: math.sin(30.0 * x), 0.0, 1.0, max_depth=1, tol=1e-15)

    def test_parameter_validation(self) -> None:
        with self.assertRaises(TypeError):
            quadrature("not callable", 0.0, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            quadrature(lambda x: x, float("-inf"), 1.0)
        with self.assertRaises(ValueError):
            quadrature(lambda x: x, 0.0, float("nan"))
        with self.assertRaises(ValueError):
            quadrature(lambda x: x, 0.0, 1.0, tol=0.0)
        with self.assertRaises(ValueError):
            quadrature(lambda x: x, 0.0, 1.0, tol=-1e-3)
        with self.assertRaises(ValueError):
            quadrature(lambda x: x, 0.0, 1.0, tol=float("nan"))
        with self.assertRaises(ValueError):
            quadrature(lambda x: x, 0.0, 1.0, max_depth=0)
        with self.assertRaises(ValueError):
            quadrature(lambda x: x, 0.0, 1.0, max_depth=61)
        with self.assertRaises(TypeError):
            quadrature(lambda x: x, 0.0, 1.0, max_depth=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            quadrature(lambda x: x, 0.0, 1.0, max_depth=3.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            quadrature(lambda x: x, 0.0, 1.0, max_evaluations=4)
        with self.assertRaises(TypeError):
            quadrature(lambda x: x, 0.0, 1.0, max_evaluations=False)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            quadrature(lambda x: x, "a", 1.0)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
