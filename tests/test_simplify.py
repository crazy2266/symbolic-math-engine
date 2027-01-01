"""Simplifier, exact arithmetic, expansion and printer tests."""

from __future__ import annotations

import unittest
from fractions import Fraction

from symcalc import (
    EvaluationError,
    Number,
    evaluate,
    expand,
    parse,
    simplify,
    to_string,
)


def s(source: str) -> str:
    return to_string(simplify(parse(source)))


class TestSimplify(unittest.TestCase):
    def test_exact_constant_folding(self) -> None:
        cases = {
            "2 + 3 * 4": "14",
            "1/2 + 1/3": "5/6",
            "(2/3)^2": "4/9",
            "4^(1/2)": "2",
            "8^(1/3)": "2",
            "(4/9)^(1/2)": "2/3",
            "4^(-1/2)": "1/2",
            "(-2)^3": "-8",
            "2^3^2": "512",
            "0^0": "1",
            "0^2": "0",
            "1^x": "1",
            "2^(1/2)": "sqrt(2)",
            "2^(-1/2)": "1/sqrt(2)",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(s(source), expected)

    def test_algebraic_identities(self) -> None:
        cases = {
            "x + 0": "x",
            "0 + x": "x",
            "x * 1": "x",
            "1 * x": "x",
            "0 * x": "0",
            "x * 0": "0",
            "x - x": "0",
            "x / x": "1",
            "(x + 1)/(x + 1)": "1",
            "x^0": "1",
            "x^1": "x",
            "x^2 * x^3": "x^5",
            "x^2 / x": "x",
            "x * x": "x^2",
            "(x + 1)^2 * (x + 1)^(-1)": "x + 1",
            "2*x + 3*x": "5*x",
            "x*y + y*x": "2*x*y",
            "x + x + x": "3*x",
            "2*(x + 1)": "2*x + 2",
            "-(x + 1)": "-x - 1",
            "(2*x)^2": "4*x^2",
            "(2*x)^(-1)": "1/(2*x)",
            "(x^2)^3": "x^6",
            "(x^(1/2))^2": "x",
            "(x^2)^(1/2)": "sqrt(x^2)",
            "x^2 * x^(-2)": "1",
            "(x + 1)^0": "1",
            "x/(x^2)": "1/x",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(s(source), expected)

    def test_exact_special_values(self) -> None:
        cases = {
            "sin(0)": "0",
            "cos(0)": "1",
            "tan(0)": "0",
            "sin(pi/2)": "1",
            "sin(pi)": "0",
            "cos(pi)": "-1",
            "sin(2*pi)": "0",
            "cos(2*pi)": "1",
            "sin(-pi/2)": "-1",
            "sin(pi/6)": "1/2",
            "cos(pi/3)": "1/2",
            "tan(pi/4)": "1",
            "asin(0)": "0",
            "asin(1)": "pi/2",
            "acos(1)": "0",
            "acos(0)": "pi/2",
            "acos(-1)": "pi",
            "atan(0)": "0",
            "atan(1)": "pi/4",
            "atan(-1)": "-pi/4",
            "sinh(0)": "0",
            "cosh(0)": "1",
            "tanh(0)": "0",
            "ln(e)": "1",
            "ln(1)": "0",
            "exp(0)": "1",
            "exp(ln(x))": "x",
            "ln(exp(x))": "x",
            "ln(e^x)": "x",
            "abs(-3)": "3",
            "abs(0)": "0",
            "abs(x^2 + 1)": "x^2 + 1",
            "abs(cos(x)^2 + 1)": "cos(x)^2 + 1",
            "abs(x - 1)": "abs(x - 1)",
            "abs(-x)": "abs(x)",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(s(source), expected)

    def test_non_simplifications_are_preserved(self) -> None:
        self.assertEqual(s("sin(1)"), "sin(1)")
        self.assertEqual(s("x + y"), "x + y")
        self.assertEqual(s("(x + 1)*(x - 1)"), "(x - 1)*(x + 1)")
        self.assertEqual(s("sqrt(x^2 + 1)"), "sqrt(x^2 + 1)")

    def test_zero_division_raises(self) -> None:
        for source in ["1/0", "0/0", "x/0", "1/(x - x)", "0^(-1)", "0^-2"]:
            with self.subTest(source=source):
                with self.assertRaises(EvaluationError):
                    simplify(parse(source))

    def test_expand(self) -> None:
        cases = {
            "(x + 1)^2": "x^2 + 2*x + 1",
            "(x + 1)*(x - 1)": "x^2 - 1",
            "(2*x + 1)*(x - 3)": "2*x^2 - 5*x - 3",
            "2*(x + 1)": "2*x + 2",
            "(x + y)^3": "x^3 + 3*x^2*y + 3*x*y^2 + y^3",
            "x*(x + 1)": "x^2 + x",
            "(x + 1)^2 - (x - 1)^2": "4*x",
            "sin((x + 1)*(x - 1))": "sin(x^2 - 1)",
            "(x + 1)^(-1)": "1/(x + 1)",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(to_string(expand(parse(source))), expected)

    def test_expand_preserves_value(self) -> None:
        expr = parse("(x + 1)^3 * (x - 2)")
        expanded = expand(expr)
        for x in [-2.0, -0.5, 0.0, 1.5, 3.0]:
            with self.subTest(x=x):
                self.assertAlmostEqual(
                    evaluate(expr, {"x": x}),
                    evaluate(expanded, {"x": x}),
                    places=12,
                )

    def test_canonical_printing(self) -> None:
        cases = {
            "1/(x^2 + 1)": "1/(x^2 + 1)",
            "x/2": "x/2",
            "-x/2": "-x/2",
            "2*x/(3*y)": "2*x/(3*y)",
            "1/(2*x)": "1/(2*x)",
            "sqrt(2)*x": "sqrt(2)*x",
            "1/(x + 1)^2": "1/(x + 1)^2",
            "1/(x*y)": "1/(x*y)",
            "2*x^2*sin(x) + x^3*cos(x)": "x^3*cos(x) + 2*x^2*sin(x)",
            "(x + 1)^2": "(x + 1)^2",
            "sin(x)/cos(x)^2": "sin(x)/cos(x)^2",
            "1/sqrt(2)": "1/sqrt(2)",
            "x^(3/2)": "x^(3/2)",
            "2*x^3/3": "2*x^3/3",
            "x/(y*z)": "x/(y*z)",
            "x/(y + z)": "x/(y + z)",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(s(source), expected)

    def test_expand_type_and_fraction(self) -> None:
        with self.assertRaises(TypeError):
            expand("x")  # type: ignore[arg-type]
        self.assertEqual(expand(Number(Fraction(3, 4))), Number(Fraction(3, 4)))
        self.assertEqual(simplify(parse("(x + 1)^2")), parse("(x + 1)^2"))


if __name__ == "__main__":
    unittest.main()
