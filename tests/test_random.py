"""Special test C: 100 random valid expressions, differentiated and checked numerically."""

from __future__ import annotations

import math
import unittest

from symcalc import bind, diff, integrate, parse, simplify, to_string
from symcalc.errors import IntegrationError
from tests.support import RandomExpressionGenerator, validate_random_derivatives


class TestRandomExpressions(unittest.TestCase):
    def test_100_random_expressions_derivative_numerical_validation(self) -> None:
        report = validate_random_derivatives(seed=20270101, count=100)
        self.assertEqual(report["requested"], 100)
        self.assertEqual(report["generated"], 100)
        self.assertEqual(len(report["cases"]), 100)
        self.assertEqual(report["summary"]["passed"], 100, msg=f"failed cases: {[c['index'] for c in report['cases'] if not c['passed']]}")
        self.assertEqual(report["summary"]["failed"], 0)
        self.assertEqual(report["summary"]["points_checked"], 300)
        self.assertLess(report["summary"]["max_abs_error"], 1e-5)
        self.assertLess(report["summary"]["max_rel_error"], 1e-5)
        for case in report["cases"]:
            with self.subTest(index=case["index"], expression=case["expression"]):
                self.assertTrue(case["passed"])
                self.assertEqual(len(case["points"]), 3)
                parsed = parse(case["expression"])
                derivative = diff(parsed, "x")
                self.assertEqual(to_string(simplify(derivative)), case["derivative"])

    def test_generator_is_deterministic(self) -> None:
        first = RandomExpressionGenerator(12345)
        second = RandomExpressionGenerator(12345)
        for _ in range(10):
            self.assertEqual(first.generate(), second.generate())

    def test_different_seeds_give_different_expressions(self) -> None:
        first = RandomExpressionGenerator(1)
        second = RandomExpressionGenerator(2)
        expressions_first = {first.generate()[1] for _ in range(5)}
        expressions_second = {second.generate()[1] for _ in range(5)}
        self.assertNotEqual(expressions_first, expressions_second)

    def test_random_integrals_that_succeed_are_checked_by_differentiation(self) -> None:
        generator = RandomExpressionGenerator(424242)
        points = [-0.87, -0.41, 0.19, 0.37, 0.73, 1.13, 1.37]
        supported = 0
        unsupported = 0
        for index in range(100):
            expr, source = generator.generate()
            try:
                primitive = integrate(expr, "x")
            except IntegrationError:
                unsupported += 1
                continue
            supported += 1
            derivative = diff(primitive, "x")
            f = bind(expr, "x")
            df = bind(derivative, "x")
            valid = 0
            for x in points:
                try:
                    original_value = f(x)
                    derivative_value = df(x)
                except Exception:
                    continue
                if not (math.isfinite(original_value) and math.isfinite(derivative_value)):
                    continue
                valid += 1
                scale = max(1.0, abs(original_value), abs(derivative_value))
                self.assertLessEqual(
                    abs(original_value - derivative_value),
                    1e-6 * scale,
                    msg=f"case {index}: integral of {source} gave {to_string(primitive)}; "
                    f"F' != f at x={x}",
                )
            self.assertGreaterEqual(valid, 1, msg=f"no valid check point for {source}")
        self.assertGreaterEqual(supported, 30)
        self.assertGreater(unsupported, 0)


if __name__ == "__main__":
    unittest.main()
