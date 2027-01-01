"""Tests for AST nodes and structural helpers."""

from __future__ import annotations

import dataclasses
import unittest
from fractions import Fraction

from symcalc import (
    Add,
    Constant,
    Div,
    Expr,
    Func,
    Mul,
    Neg,
    Number,
    Pow,
    Sub,
    Symbol,
    free_symbols,
    to_string,
)
from symcalc.ast import depends_on, validate_expr, var_name


class TestAST(unittest.TestCase):
    def test_number_coercion(self) -> None:
        self.assertEqual(Number(3).value, Fraction(3))
        self.assertEqual(Number(Fraction(2, 5)).value, Fraction(2, 5))
        self.assertEqual(Number("1/4").value, Fraction(1, 4))
        self.assertEqual(Number(0.5).value, Fraction(1, 2))
        self.assertEqual(Number(0.1).value, Fraction(1, 10))
        with self.assertRaises(TypeError):
            Number(True)
        with self.assertRaises(ValueError):
            Number(float("nan"))
        with self.assertRaises(ValueError):
            Number(float("inf"))
        with self.assertRaises(TypeError):
            Number(object())

    def test_node_validation(self) -> None:
        with self.assertRaises(ValueError):
            Constant("tau")
        with self.assertRaises(ValueError):
            Symbol("")
        with self.assertRaises(ValueError):
            Symbol("1x")
        with self.assertRaises(ValueError):
            Symbol("x y")
        with self.assertRaises(ValueError):
            Symbol("sin")
        with self.assertRaises(ValueError):
            Symbol("pi")
        with self.assertRaises(ValueError):
            Func("unknown", Symbol("x"))
        self.assertEqual(Func("sin", Symbol("x")).name, "sin")
        self.assertEqual(Constant("pi").name, "pi")

    def test_immutability_and_hashing(self) -> None:
        x = Symbol("x")
        expr = Add(x, Number(1))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            expr.left = Number(2)  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            x.name = "y"  # type: ignore[misc]
        self.assertEqual(expr, Add(Symbol("x"), Number(1)))
        self.assertEqual(hash(expr), hash(Add(Symbol("x"), Number(1))))
        self.assertEqual(len({expr, Add(Symbol("x"), Number(1))}), 1)

    def test_children_walk_and_counts(self) -> None:
        x = Symbol("x")
        expr = Add(Mul(Number(2), Pow(x, Number(3))), Func("sin", x))
        self.assertEqual(expr.children(), (expr.left, expr.right))
        self.assertEqual(expr.node_count(), 8)
        self.assertEqual(len(list(expr.walk())), 8)
        self.assertEqual(Number(5).children(), ())
        self.assertEqual(Neg(x).children(), (x,))
        self.assertEqual(Sub(x, Number(1)).children(), (x, Number(1)))
        self.assertEqual(Div(x, Number(2)).children(), (x, Number(2)))
        self.assertEqual(Pow(x, Number(2)).children(), (x, Number(2)))
        self.assertEqual(Func("cos", x).children(), (x,))

    def test_free_symbols_and_dependence(self) -> None:
        x, y = Symbol("x"), Symbol("y")
        expr = Add(Mul(x, Func("sin", y)), Constant("pi"))
        self.assertEqual(free_symbols(expr), {"x", "y"})
        self.assertTrue(depends_on(expr, "x"))
        self.assertTrue(depends_on(expr, "y"))
        self.assertFalse(depends_on(expr, "z"))
        self.assertFalse(depends_on(Number(2), "x"))

    def test_validate_expr_and_var_name(self) -> None:
        with self.assertRaises(TypeError):
            validate_expr("x")
        with self.assertRaises(TypeError):
            var_name(3)
        with self.assertRaises(ValueError):
            var_name("sin")
        self.assertEqual(var_name("x"), "x")
        self.assertEqual(var_name(Symbol("y")), "y")

    def test_to_string_basic_rendering(self) -> None:
        x = Symbol("x")
        self.assertEqual(to_string(Add(Number(2), Mul(Number(3), Number(4)))), "2 + 3*4")
        self.assertEqual(to_string(Neg(Pow(x, Number(2)))), "-x^2")
        self.assertEqual(to_string(Div(x, Add(x, Number(1)))), "x/(x + 1)")
        self.assertEqual(to_string(Number(Fraction(-3, 4))), "-3/4")
        with self.assertRaises(TypeError):
            to_string("x")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
