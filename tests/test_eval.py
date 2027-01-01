"""Numeric evaluation tests, including domain and overflow errors."""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from symcalc import (
    Constant,
    EvaluationError,
    DomainError,
    Func,
    Number,
    ParseError,
    Symbol,
    bind,
    evaluate,
    parse,
    simplify,
)


class TestEvaluation(unittest.TestCase):
    def test_arithmetic_and_variables(self) -> None:
        self.assertEqual(evaluate(parse("2 + 3 * 4")), 14.0)
        self.assertEqual(evaluate(parse("x^2 + 2*x + 1"), {"x": 3}), 16.0)
        self.assertEqual(evaluate(parse("x + y"), {"x": Fraction(1, 2), "y": 0.25}), 0.75)
        self.assertEqual(evaluate(parse("pi")), math.pi)
        self.assertEqual(evaluate(parse("e")), math.e)
        env = {"x": 2.0, "unused": 10.0}
        self.assertEqual(evaluate(parse("x * 3"), env), 6.0)
        self.assertEqual(env, {"x": 2.0, "unused": 10.0})

    def test_functions(self) -> None:
        cases = {
            "sin(pi/2)": 1.0,
            "cos(pi)": -1.0,
            "tan(pi/4)": 1.0,
            "asin(1)": math.pi / 2,
            "acos(1)": 0.0,
            "atan(1)": math.pi / 4,
            "sinh(0)": 0.0,
            "cosh(0)": 1.0,
            "tanh(0)": 0.0,
            "exp(1)": math.e,
            "ln(e)": 1.0,
            "log(e)": 1.0,
            "sqrt(16)": 4.0,
            "abs(-3.5)": 3.5,
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertAlmostEqual(evaluate(parse(source)), expected, places=12)

    def test_nested_evaluation(self) -> None:
        expr = parse("sin(cos(tan(x))) + exp(ln(x^2 + 1)) / sqrt(4)")
        x = 0.4
        expected = math.sin(math.cos(math.tan(x))) + (x * x + 1) / 2
        self.assertAlmostEqual(evaluate(expr, {"x": x}), expected, places=12)

    def test_zero_power_convention(self) -> None:
        self.assertEqual(evaluate(parse("0^0")), 1.0)
        self.assertEqual(evaluate(parse("0^2")), 0.0)
        self.assertEqual(evaluate(parse("(-2)^3")), -8.0)
        self.assertEqual(evaluate(parse("(-2)^-2")), 0.25)

    def test_unbound_and_bad_environment(self) -> None:
        with self.assertRaises(EvaluationError):
            evaluate(parse("x + 1"))
        with self.assertRaises(EvaluationError):
            evaluate(parse("x + y"), {"x": 1})
        with self.assertRaises(EvaluationError):
            evaluate(parse("x"), {"x": float("nan")})
        with self.assertRaises(EvaluationError):
            evaluate(parse("x"), {"x": float("inf")})
        with self.assertRaises(EvaluationError):
            evaluate(parse("x"), {"x": 1 + 2j})
        with self.assertRaises(EvaluationError):
            evaluate(parse("x"), {"x": "abc"})
        with self.assertRaises(EvaluationError):
            evaluate(parse("x"), {"pi": 3})
        with self.assertRaises(EvaluationError):
            evaluate(parse("x"), {1: 2})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            evaluate(parse("x"), [("x", 1)])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate("x")  # type: ignore[arg-type]

    def test_division_and_domain_errors(self) -> None:
        domain_cases = [
            "1/0",
            "x/(x - 1)",
            "sqrt(-1)",
            "ln(0)",
            "ln(-1)",
            "log(-2)",
            "asin(2)",
            "acos(-2)",
            "(-2)^(1/2)",
            "(-8)^(1/3)",
        ]
        for source in domain_cases:
            with self.subTest(source=source):
                env = {"x": 1} if "x" in source else None
                with self.assertRaises(EvaluationError):
                    evaluate(parse(source), env)
        with self.assertRaises(DomainError):
            evaluate(parse("ln(-1)"))
        with self.assertRaises(DomainError):
            evaluate(parse("(-2)^(1/2)"))
        with self.assertRaises(EvaluationError):
            evaluate(parse("0^-1"))
        self.assertTrue(issubclass(DomainError, EvaluationError))

    def test_overflow_errors(self) -> None:
        with self.assertRaises(EvaluationError):
            evaluate(parse("exp(1000)"))
        with self.assertRaises(EvaluationError):
            evaluate(parse("10^308 * 10^308"))
        with self.assertRaises(EvaluationError):
            evaluate(parse("10^400"))
        with self.assertRaises(EvaluationError):
            evaluate(parse("2^(10^20)"))
        with self.assertRaises(EvaluationError):
            evaluate(parse("1e308 + 1e308"))
        with self.assertRaises(EvaluationError):
            evaluate(parse("cosh(1000)"))
        with self.assertRaises(EvaluationError):
            evaluate(parse("(10^308 * 10^308)^0"))

    def test_bind(self) -> None:
        function = bind(parse("x^2 + sin(x)"), "x")
        self.assertAlmostEqual(function(1.5), 2.25 + math.sin(1.5), places=12)
        constant_function = bind(parse("2*pi"), Symbol("t"))
        self.assertAlmostEqual(constant_function(123), 2 * math.pi, places=12)
        with self.assertRaises(EvaluationError):
            bind(parse("x + y"), "x")
        with self.assertRaises(ValueError):
            bind(parse("x"), "sin")
        with self.assertRaises(TypeError):
            bind(parse("x"), 3)  # type: ignore[arg-type]

    def test_raw_ast_evaluation(self) -> None:
        x = Symbol("x")
        expr = Func("sin", x)
        self.assertAlmostEqual(evaluate(expr, {"x": math.pi / 2}), 1.0, places=12)
        self.assertAlmostEqual(evaluate(Func("log", Constant("e"))), 1.0, places=12)
        self.assertEqual(evaluate(Func("sqrt", Number(9))), 3.0)
        self.assertEqual(evaluate(Func("abs", Number(-4))), 4.0)


if __name__ == "__main__":
    unittest.main()
