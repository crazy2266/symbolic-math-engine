"""Symbolic differentiation tests."""

from __future__ import annotations

import math
import unittest

from symcalc import (
    DifferentiationError,
    Sub,
    bind,
    diff,
    differentiate,
    evaluate,
    parse,
    simplify,
    to_string,
)
from tests.support import numerical_derivative


def d(source: str, order: int = 1) -> str:
    return to_string(diff(parse(source), "x", order))


class TestDifferentiation(unittest.TestCase):
    def assertNumericDerivative(self, source: str, points: list[float], order: int = 1) -> None:
        expr = simplify(parse(source))
        derivative = diff(expr, "x", order)
        previous = expr if order == 1 else diff(expr, "x", order - 1)
        f = bind(previous, "x")
        df = bind(derivative, "x")
        for x in points:
            with self.subTest(source=source, x=x):
                numeric = numerical_derivative(f, x)
                symbolic = df(x)
                self.assertAlmostEqual(symbolic, numeric, delta=1e-5 * max(1.0, abs(numeric)))

    def test_basic_rules(self) -> None:
        cases = {
            "x": "1",
            "7": "0",
            "pi": "0",
            "y": "0",
            "x^2": "2*x",
            "x^3": "3*x^2",
            "x^5": "5*x^4",
            "1/x": "-1/x^2",
            "sqrt(x)": "1/(2*sqrt(x))",
            "x^(3/2)": "3*sqrt(x)/2",
            "3*x^2 + 2*x + 1": "6*x + 2",
            "x^2 + 2*x + 1": "2*x + 2",
            "x^3 - 4*x + 5": "3*x^2 - 4",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(d(source), expected)

    def test_product_and_quotient_rules(self) -> None:
        cases = {
            "x*sin(x)": "x*cos(x) + sin(x)",
            "x^2*exp(x)": "x^2*exp(x) + 2*x*exp(x)",
            "x*ln(x)": "ln(x) + 1",
            "x/(x + 1)": "-x/(x + 1)^2 + 1/(x + 1)",
            "sin(x)/x": "cos(x)/x - sin(x)/x^2",
            "(x^2 + 1)/(x - 1)": "2*x/(x - 1) - (x^2 + 1)/(x - 1)^2",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(d(source), expected)

    def test_chain_rule_and_functions(self) -> None:
        cases = {
            "sin(x^2)": "2*x*cos(x^2)",
            "cos(3*x)": "-3*sin(3*x)",
            "tan(x)": "1/cos(x)^2",
            "exp(3*x)": "3*exp(3*x)",
            "ln(x^2 + 1)": "2*x/(x^2 + 1)",
            "ln(x)": "1/x",
            "log(x)": "1/x",
            "asin(x)": "1/sqrt(-x^2 + 1)",
            "acos(x)": "-1/sqrt(-x^2 + 1)",
            "atan(x)": "1/(x^2 + 1)",
            "sinh(x)": "cosh(x)",
            "cosh(x)": "sinh(x)",
            "tanh(x)": "1/cosh(x)^2",
            "sin(cos(tan(x)))": "-cos(cos(tan(x)))*sin(tan(x))/cos(x)^2",
            "abs(x)": "abs(x)/x",
            "abs(x^2)": "2*x",
            "x*abs(x)": "2*abs(x)",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(d(source), expected)

    def test_exponential_and_general_power_rules(self) -> None:
        self.assertEqual(d("exp(x)"), "exp(x)")
        self.assertEqual(d("e^x"), "e^x")
        self.assertEqual(d("2^x"), "2^x*ln(2)")
        self.assertEqual(d("x^x"), "x^x*(ln(x) + 1)")
        self.assertEqual(d("a^x"), "a^x*ln(a)")
        self.assertEqual(d("(-2)^3"), "0")
        self.assertEqual(d("(x^2 + 1)^3"), "6*x*(x^2 + 1)^2")
        self.assertEqual(d("(x^2 + 1)^(1/2)"), "x/sqrt(x^2 + 1)")

    def test_negative_constant_base_errors(self) -> None:
        for source in ["(-2)^x", "0^x", "(-2)^(2*x)"]:
            with self.subTest(source=source):
                with self.assertRaises(DifferentiationError):
                    diff(parse(source), "x")
        self.assertTrue(issubclass(DifferentiationError, Exception))

    def test_higher_order_and_alias(self) -> None:
        self.assertEqual(d("x^4", 4), "24")
        self.assertEqual(d("x^4", 5), "0")
        self.assertEqual(d("sin(x)", 4), "sin(x)")
        self.assertEqual(d("cos(x)", 2), "-cos(x)")
        self.assertEqual(d("x^3*sin(x)", 2), "-x^3*sin(x) + 6*x^2*cos(x) + 6*x*sin(x)")
        self.assertEqual(diff(parse("x^2"), "x", 0), simplify(parse("x^2")))
        self.assertIs(differentiate, diff)

    def test_derivative_of_raw_sub_div_neg(self) -> None:
        self.assertEqual(to_string(diff(parse("x - x^2"), "x")), "-2*x + 1")
        self.assertEqual(to_string(diff(parse("-x^3"), "x")), "-3*x^2")
        self.assertEqual(to_string(diff(parse("(x + 1)/(x - 1)"), "x")), "1/(x - 1) - (x + 1)/(x - 1)^2")

    def test_numeric_validation_of_derivatives(self) -> None:
        self.assertNumericDerivative("x^3*sin(x)", [-1.2, -0.3, 0.4, 1.7])
        self.assertNumericDerivative("x^3*sin(x)", [-1.2, 0.4, 1.7], order=2)
        self.assertNumericDerivative("x^x", [0.4, 1.3, 2.1])
        self.assertNumericDerivative("(x^2 + 1)^x", [0.3, 1.1, 2.0])
        self.assertNumericDerivative("sin(cos(tan(x)))", [-0.7, 0.2, 0.6])
        self.assertNumericDerivative("ln(x^2 + 1)/sqrt(x^2 + 2)", [-1.1, 0.4, 1.5])
        self.assertNumericDerivative("abs(x)", [-2.3, -0.6, 0.8, 1.9])
        self.assertNumericDerivative("x*abs(x)", [-2.3, -0.6, 0.8, 1.9])
        self.assertNumericDerivative("exp(x)*sin(x)/(1 + x^2)", [-0.9, 0.5, 1.4])
        self.assertNumericDerivative("sqrt(x^2 + 1)/(x + 2)", [-0.7, 0.3, 1.2])
        self.assertNumericDerivative("2^x*cos(3*x)", [-0.8, 0.4, 1.3])
        self.assertNumericDerivative("x^4*sin(x)", [-1.1, 0.4, 1.6], order=3)

    def test_errors(self) -> None:
        with self.assertRaises(TypeError):
            diff("x")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            diff(parse("x"), "sin")
        with self.assertRaises(ValueError):
            diff(parse("x"), "x", -1)
        with self.assertRaises(TypeError):
            diff(parse("x"), "x", 1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff(parse("x"), "x", True)  # type: ignore[arg-type]
        self.assertEqual(evaluate(diff(parse("x"), "y")), 0.0)


if __name__ == "__main__":
    unittest.main()
