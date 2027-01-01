"""Special tests A (derivatives), B (integral), and D (syntax and exceptions)."""

from __future__ import annotations

import math
import unittest

from symcalc import (
    DifferentiationError,
    DomainError,
    EvaluationError,
    IntegrationError,
    LexError,
    NumericalIntegrationError,
    ParseError,
    Sub,
    bind,
    diff,
    evaluate,
    integrate,
    parse,
    quadrature,
    simplify,
    to_string,
)
from tests.support import numerical_derivative


class TestSpecialA(unittest.TestCase):
    """A. First and second derivatives of x^3 sin(x)."""

    def test_first_derivative(self) -> None:
        expr = parse("x^3*sin(x)")
        first = diff(expr, "x", 1)
        self.assertEqual(to_string(first), "x^3*cos(x) + 3*x^2*sin(x)")
        expected = parse("x^3*cos(x) + 3*x^2*sin(x)")
        self.assertEqual(simplify(Sub(first, expected)), parse("0"))

    def test_second_derivative(self) -> None:
        expr = parse("x^3*sin(x)")
        first = diff(expr, "x", 1)
        second = diff(expr, "x", 2)
        self.assertEqual(second, diff(first, "x", 1))
        self.assertEqual(
            to_string(second),
            "-x^3*sin(x) + 6*x^2*cos(x) + 6*x*sin(x)",
        )
        expected = parse("-x^3*sin(x) + 6*x^2*cos(x) + 6*x*sin(x)")
        self.assertEqual(simplify(Sub(second, expected)), parse("0"))

    def test_numeric_verification(self) -> None:
        expr = parse("x^3*sin(x)")
        first = bind(diff(expr, "x", 1), "x")
        second = bind(diff(expr, "x", 2), "x")
        f = bind(expr, "x")
        for x in [0.35, 1.1, 1.9, -0.8]:
            with self.subTest(x=x):
                self.assertAlmostEqual(first(x), numerical_derivative(f, x), delta=1e-7)
                self.assertAlmostEqual(second(x), numerical_derivative(first, x), delta=1e-5)

    def test_explicit_values(self) -> None:
        x = 1.3
        expr = parse("x^3*sin(x)")
        first = diff(expr, "x", 1)
        second = diff(expr, "x", 2)
        self.assertAlmostEqual(
            evaluate(first, {"x": x}),
            x**3 * math.cos(x) + 3 * x**2 * math.sin(x),
            places=12,
        )
        self.assertAlmostEqual(
            evaluate(second, {"x": x}),
            -x**3 * math.sin(x) + 6 * x**2 * math.cos(x) + 6 * x * math.sin(x),
            places=12,
        )


class TestSpecialB(unittest.TestCase):
    """B. Integral from 0 to pi/2 of sin(x)/(1+cos^2(x)) dx."""

    def test_symbolic_antiderivative(self) -> None:
        integrand = parse("sin(x)/(1 + cos(x)^2)")
        primitive = integrate(integrand, "x")
        self.assertEqual(to_string(primitive), "-atan(cos(x))")
        self.assertEqual(simplify(Sub(diff(primitive, "x"), integrand)), parse("0"))
        value = evaluate(primitive, {"x": math.pi / 2}) - evaluate(primitive, {"x": 0.0})
        self.assertAlmostEqual(value, math.pi / 4, places=15)

    def test_numerical_adaptive_simpson(self) -> None:
        function = lambda x: math.sin(x) / (1.0 + math.cos(x) ** 2)
        result = quadrature(function, 0.0, math.pi / 2.0, tol=1e-12)
        self.assertAlmostEqual(result.value, math.pi / 4, delta=1e-11)
        self.assertLessEqual(result.estimated_error, 1e-12)
        self.assertTrue(result.converged)
        self.assertGreater(result.evaluations, 5)
        self.assertGreaterEqual(result.max_depth_used, 2)


class TestSpecialD(unittest.TestCase):
    """D. Precedence, parentheses, negatives, nested functions, exceptions."""

    def test_precedence(self) -> None:
        cases = {
            "2 + 3 * 4": 14.0,
            "(2 + 3) * 4": 20.0,
            "2 ^ 3 ^ 2": 512.0,
            "-2 ^ 2": -4.0,
            "(-2)^2": 4.0,
            "2^-2": 0.25,
            "1 - 2 - 3": -4.0,
            "8 / 4 / 2": 1.0,
            "2 * 3 ^ 2": 18.0,
            "2 ^ 2 * 3": 12.0,
            "2 + 3 * 4 ^ 2": 50.0,
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertAlmostEqual(evaluate(simplify(parse(source))), expected)

    def test_parentheses(self) -> None:
        cases = {
            "(2 + 3) * (4 - 1)": 15.0,
            "((2 + 3) * 4 - 2) / 3": 6.0,
            "2 * (3 + (4 - 1) * 2)": 18.0,
            "(-(2 + 3)) ^ 2": 25.0,
            "-(-(-2))": -2.0,
            "(x + 1) * (x - 1)": 0.0,
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertAlmostEqual(evaluate(parse(source), {"x": 1.0}), expected)

    def test_negatives(self) -> None:
        self.assertEqual(to_string(simplify(parse("(-x)^2"))), "x^2")
        self.assertEqual(to_string(diff(parse("-x^2"), "x")), "-2*x")
        self.assertAlmostEqual(evaluate(parse("-2 * -3")), 6.0)
        self.assertAlmostEqual(evaluate(parse("(-2)^-3")), -0.125)
        self.assertAlmostEqual(evaluate(parse("-3^2")), -9.0)
        self.assertAlmostEqual(evaluate(parse("(-3)^2")), 9.0)
        self.assertAlmostEqual(
            evaluate(parse("sin(-x)"), {"x": 0.4}),
            -math.sin(0.4),
            places=12,
        )
        self.assertAlmostEqual(evaluate(parse("-(-x)"), {"x": 2.5}), 2.5)
        self.assertEqual(to_string(simplify(parse("-(-x^2 + 1)"))), "x^2 - 1")

    def test_nested_functions(self) -> None:
        x = 0.4
        self.assertAlmostEqual(
            evaluate(parse("sin(cos(tan(x)))"), {"x": x}),
            math.sin(math.cos(math.tan(x))),
            places=12,
        )
        self.assertEqual(to_string(simplify(parse("exp(ln(x^2 + 1))"))), "x^2 + 1")
        self.assertEqual(to_string(simplify(parse("ln(exp(x))"))), "x")
        self.assertAlmostEqual(
            evaluate(parse("sqrt(abs(x^2 - 1))"), {"x": 2.0}),
            math.sqrt(3.0),
            places=12,
        )
        self.assertAlmostEqual(
            evaluate(parse("atan(sin(cos(x)))"), {"x": 0.5}),
            math.atan(math.sin(math.cos(0.5))),
            places=12,
        )
        expr = parse("sin(cos(exp(atan(x^2 + 1))))")
        self.assertAlmostEqual(
            evaluate(expr, {"x": 0.3}),
            math.sin(math.cos(math.exp(math.atan(0.3**2 + 1)))),
            places=12,
        )
        derivative = diff(expr, "x")
        f = bind(expr, "x")
        df = bind(derivative, "x")
        self.assertAlmostEqual(df(0.3), numerical_derivative(f, 0.3), delta=1e-6)

    def test_syntax_exceptions(self) -> None:
        lex_cases = ["1 @ 2", "x²", "π", "√x"]
        parse_cases = [
            "",
            "x +",
            "(x + 1",
            "x + 1)",
            "sin()",
            "sin(x, y)",
            "foo(x)",
            "sin x",
            "2 3",
            "()",
            "1..2",
            "x ^",
            "x(x + 1)",
        ]
        for source in lex_cases:
            with self.subTest(source=source):
                with self.assertRaises(LexError):
                    parse(source)
        for source in parse_cases:
            with self.subTest(source=source):
                with self.assertRaises(ParseError):
                    parse(source)

    def test_evaluation_exceptions(self) -> None:
        cases = [
            ("1/0", None, EvaluationError),
            ("x + 1", None, EvaluationError),
            ("sqrt(-1)", None, DomainError),
            ("ln(0)", None, DomainError),
            ("asin(2)", None, DomainError),
            ("(-2)^(1/2)", None, DomainError),
            ("exp(1000)", None, EvaluationError),
            ("x / (x - 1)", {"x": 1.0}, EvaluationError),
        ]
        for source, env, error in cases:
            with self.subTest(source=source):
                with self.assertRaises(error):
                    evaluate(parse(source), env)

    def test_calculus_and_numeric_exceptions(self) -> None:
        with self.assertRaises(DifferentiationError):
            diff(parse("(-2)^x"), "x")
        with self.assertRaises(IntegrationError):
            integrate(parse("exp(x^2)"), "x")
        with self.assertRaises(IntegrationError):
            integrate(parse("sin(x)/x"), "x")
        with self.assertRaises(IntegrationError):
            integrate(parse("abs(x)"), "x")
        with self.assertRaises(NumericalIntegrationError):
            quadrature(lambda x: 1.0 / x, 0.0, 1.0)
        with self.assertRaises(NumericalIntegrationError):
            quadrature(lambda x: math.sin(50.0 * x), 0.0, 1.0, max_depth=1, tol=1e-12)


if __name__ == "__main__":
    unittest.main()
