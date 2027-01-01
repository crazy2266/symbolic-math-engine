"""Parser, precedence, implicit multiplication and error-handling tests."""

from __future__ import annotations

import unittest
from fractions import Fraction

from symcalc import (
    Add,
    Constant,
    Div,
    Func,
    Mul,
    Neg,
    Number,
    Pow,
    Sub,
    Symbol,
    evaluate,
    parse,
    simplify,
    to_string,
)
from symcalc.errors import LexError, ParseError, SymCalcError


def value(source: str) -> float:
    return evaluate(simplify(parse(source)))


class TestParser(unittest.TestCase):
    def test_atoms_and_numeric_literals(self) -> None:
        self.assertEqual(parse("42"), Number(42))
        self.assertEqual(parse("3.5"), Number(Fraction(7, 2)))
        self.assertEqual(parse(".5"), Number(Fraction(1, 2)))
        self.assertEqual(parse("5."), Number(5))
        self.assertEqual(parse("1e-3"), Number(Fraction(1, 1000)))
        self.assertEqual(parse("2.5E+2"), Number(Fraction(250)))
        self.assertEqual(parse("pi"), Constant("pi"))
        self.assertEqual(parse("e"), Constant("e"))
        self.assertEqual(parse("x"), Symbol("x"))
        self.assertEqual(parse("foo_1"), Symbol("foo_1"))
        self.assertEqual(parse("  1 +\t2\n"), Add(Number(1), Number(2)))

    def test_arithmetic_precedence(self) -> None:
        cases = {
            "2 + 3 * 4": 14,
            "(2 + 3) * 4": 20,
            "2 * 3 + 4": 10,
            "2 + 3 - 4": 1,
            "10 - 3 - 2": 5,
            "8 / 4 / 2": 1,
            "2 * 3 / 4": 1.5,
            "2 / 3 * 4": 8 / 3,
            "2 + 3 * 4 - 5": 9,
            "100 / 5 / 2 + 3 * 2": 16,
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertAlmostEqual(value(source), expected)

    def test_power_and_unary_precedence(self) -> None:
        cases = {
            "2 ^ 3 ^ 2": 512,
            "2 ** 3 ** 2": 512,
            "(2 ^ 3) ^ 2": 64,
            "2 ^ (3 ^ 2)": 512,
            "-2 ^ 2": -4,
            "(-2) ^ 2": 4,
            "2 ^ -3": 0.125,
            "2 ^ (-3)": 0.125,
            "(-2) ^ -2": 0.25,
            "-2 ^ -2": -0.25,
            "2 ^ -3 ^ 2": 1 / 512,
            "2 ^ 3 * 4": 32,
            "2 * 3 ^ 2": 18,
            "--3": 3,
            "---3": -3,
            "+-3": -3,
            "-+3": -3,
            "2 * -3": -6,
            "2 / -4": -0.5,
            "2 -- 3": 5,
            "2 + -3": -1,
            "-(-3)": 3,
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertAlmostEqual(value(source), expected)

    def test_raw_ast_shapes(self) -> None:
        x = Symbol("x")
        self.assertEqual(parse("2 + 3 * 4"), Add(Number(2), Mul(Number(3), Number(4))))
        self.assertEqual(parse("10 - 3 - 2"), Sub(Sub(Number(10), Number(3)), Number(2)))
        self.assertEqual(parse("8 / 4 / 2"), Div(Div(Number(8), Number(4)), Number(2)))
        self.assertEqual(parse("2 ^ 3 ^ 2"), Pow(Number(2), Pow(Number(3), Number(2))))
        self.assertEqual(parse("-x ^ 2"), Neg(Pow(x, Number(2))))
        self.assertEqual(parse("(-x) ^ 2"), Pow(Neg(x), Number(2)))
        self.assertEqual(
            parse("x^3*sin(x)"),
            Mul(Pow(x, Number(3)), Func("sin", x)),
        )
        self.assertEqual(parse("sqrt(x)"), Pow(x, Number(Fraction(1, 2))))
        self.assertEqual(parse("log(x)"), Func("ln", x))
        self.assertEqual(parse("2 * (x + 1)"), Mul(Number(2), Add(x, Number(1))))
        self.assertEqual(parse("2x"), Mul(Number(2), x))
        self.assertEqual(parse("2x^2"), Mul(Number(2), Pow(x, Number(2))))
        self.assertEqual(parse("x sin(x)"), Mul(x, Func("sin", x)))
        self.assertEqual(parse("sin(x)cos(x)"), Mul(Func("sin", x), Func("cos", x)))
        self.assertEqual(parse("(x+1)(x-1)"), Mul(Add(x, Number(1)), Sub(x, Number(1))))
        self.assertEqual(parse("2pi"), Mul(Number(2), Constant("pi")))
        self.assertEqual(parse("2e"), Mul(Number(2), Constant("e")))
        self.assertEqual(parse("x^2y"), Mul(Pow(x, Number(2)), Symbol("y")))

    def test_implicit_multiplication(self) -> None:
        cases = {
            "2x": 2,
            "2x + 3x": 5,
            "2x^2": 2,
            "2(x+1)": 4,
            "(x+1)(x-1)": 0,
            "2sin(x)cos(x)": 2 * 0.8414709848078965 * 0.5403023058681398,
            "sin(x)cos(x)": 0.8414709848078965 * 0.5403023058681398,
            "x y": 1,
            "2pi": 2 * 3.141592653589793,
            "1/2x": 0.5,
            "2x/3": 2 / 3,
            "x^2y": 1,
        }
        env = {"x": 1.0, "y": 1.0}
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertAlmostEqual(evaluate(parse(source), env), expected)

    def test_nested_functions(self) -> None:
        x = Symbol("x")
        self.assertEqual(
            parse("sin(cos(tan(x)))"),
            Func("sin", Func("cos", Func("tan", x))),
        )
        self.assertEqual(
            parse("exp(ln(x^2+1))"),
            Func("exp", Func("ln", Add(Pow(x, Number(2)), Number(1)))),
        )
        self.assertAlmostEqual(
            evaluate(parse("sin(cos(tan(x)))"), {"x": 0.4}),
            0.7906968477465013,
            places=12,
        )
        self.assertAlmostEqual(evaluate(parse("sin(x)^2"), {"x": 0.7}), 0.41501642854987947, places=12)
        self.assertAlmostEqual(evaluate(parse("sin(x^2)"), {"x": 0.7}), 0.4706258881711580, places=12)

    def test_printer_roundtrip(self) -> None:
        sources = [
            "x^3*sin(x)",
            "2 + 3 * 4",
            "1/(x^2+1)",
            "sin(x)/(1+cos(x)^2)",
            "x/2",
            "1/(2*x)",
            "sqrt(2)*x",
            "-(x+1)",
            "2*(x+1)",
            "x^(3/2)",
            "1/(x+1)^2",
            "abs(x - 1)",
            "sin(x)^2 + cos(x)^2",
            "2*x/(3*y)",
        ]
        for source in sources:
            with self.subTest(source=source):
                expr = simplify(parse(source))
                rendered = to_string(expr)
                reparsed = simplify(parse(rendered))
                self.assertEqual(reparsed, expr)
                self.assertEqual(simplify(parse(to_string(parse(source)))), expr)

    def test_lexer_errors(self) -> None:
        bad_sources = ["1 @ 2", "x & y", "π", "x²", "√x", "x = 1", "x; y", "[x]", '"x"']
        for source in bad_sources:
            with self.subTest(source=source):
                with self.assertRaises(LexError):
                    parse(source)

    def test_parser_errors(self) -> None:
        bad_sources = [
            "",
            "   ",
            "x +",
            "* x",
            "x + * 2",
            "(x + 1",
            "x + 1)",
            "sin()",
            "sin(x, y)",
            "sin(x,)",
            "sin(,x)",
            "foo(x)",
            "sin x",
            "2 3",
            "(x + 1)2",
            "x(x + 1)",
            "()",
            "1..2",
            "1.2.3",
            "x ^",
            "^ 2",
            "sin(",
            "sin(x))",
            ",",
            "x, y",
            "1e+",
            "2 + / 3",
            "x + +",
        ]
        for source in bad_sources:
            with self.subTest(source=source):
                with self.assertRaises(ParseError):
                    parse(source)

    def test_parser_limits_and_type_errors(self) -> None:
        with self.assertRaises(TypeError):
            parse(123)  # type: ignore[arg-type]
        with self.assertRaises(LexError):
            parse("x" * 10001)
        with self.assertRaises(LexError):
            parse("x+" * 2600 + "x")
        with self.assertRaises(ParseError):
            parse("(" * 300 + "x" + ")" * 300)
        with self.assertRaises(ParseError):
            parse("1e1000000000")
        with self.assertRaises(ParseError):
            parse("1e-1000000000")

    def test_malicious_source_is_never_executed(self) -> None:
        malicious = [
            "__import__('os').system('echo hacked')",
            "__import__('os')",
            "open('secret.txt')",
            "x.__class__",
            "eval('1+1')",
            "exec('x=1')",
        ]
        for source in malicious:
            with self.subTest(source=source):
                with self.assertRaises(SymCalcError):
                    parse(source)


if __name__ == "__main__":
    unittest.main()
