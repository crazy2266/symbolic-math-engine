"""Symbolic indefinite integration tests with numeric derivative verification."""

from __future__ import annotations

import math
import unittest

from symcalc import (
    IntegrationError,
    Sub,
    Symbol,
    diff,
    evaluate,
    integrate,
    parse,
    simplify,
    to_string,
)

DEFAULT_POINTS = [0.23, 0.47, 0.81, 1.37, 1.93, 2.41, 3.17, 4.11, -0.37, -0.73, -1.37]


class TestIntegration(unittest.TestCase):
    def assertAntiderivative(
        self,
        source: str,
        expected: str | None = None,
        points: list[float] | None = None,
        var: str = "x",
    ) -> None:
        expr = parse(source)
        primitive = integrate(expr, var)
        if expected is not None:
            self.assertEqual(to_string(primitive), expected, msg=f"integral of {source}")
        derivative = diff(primitive, var)
        checked = 0
        for point in points or DEFAULT_POINTS:
            try:
                original_value = evaluate(expr, {var: point})
                derivative_value = evaluate(derivative, {var: point})
            except Exception:
                continue
            if not (math.isfinite(original_value) and math.isfinite(derivative_value)):
                continue
            checked += 1
            tolerance = 1e-7 * max(1.0, abs(original_value), abs(derivative_value))
            self.assertLessEqual(
                abs(original_value - derivative_value),
                tolerance,
                msg=f"F' != f for integral of {source} at {var}={point}: "
                f"{derivative_value} vs {original_value}",
            )
        self.assertGreaterEqual(checked, 2, msg=f"not enough valid sample points for {source}")

    def test_constant_and_polynomial_rules(self) -> None:
        cases = {
            "0": "0",
            "5": "5*x",
            "pi": "pi*x",
            "x": "x^2/2",
            "x^2": "x^3/3",
            "x^3": "x^4/4",
            "x^2 + 2*x + 1": "x^3/3 + x^2 + x",
            "3*x^2 + 2*x + 1": "x^3 + x^2 + x",
            "x^5 - 3*x^2 + 7": "x^6/6 - x^3 + 7*x",
            "2*x + 3": "x^2 + 3*x",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertAntiderivative(source, expected)

    def test_power_rule_and_linear_base(self) -> None:
        cases = {
            "sqrt(x)": "2*x^(3/2)/3",
            "x^(3/2)": "2*x^(5/2)/5",
            "1/x": "ln(abs(x))",
            "1/(2*x + 1)": "ln(abs(2*x + 1))/2",
            "(2*x + 1)^3": "(2*x + 1)^4/8",
            "sqrt(2*x + 1)": "(2*x + 1)^(3/2)/3",
            "1/(3*x - 2)^2": "-1/(3*(3*x - 2))",
            "1/(x + 1)^2": "-1/(x + 1)",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertAntiderivative(source, expected)

    def test_trigonometric_hyperbolic_and_exponential(self) -> None:
        cases = {
            "sin(x)": "-cos(x)",
            "cos(3*x + 1)": "sin(3*x + 1)/3",
            "tan(x)": "-ln(abs(cos(x)))",
            "sinh(x)": "cosh(x)",
            "cosh(x)": "sinh(x)",
            "tanh(x)": "ln(cosh(x))",
            "exp(3*x)": "exp(3*x)/3",
            "2^x": "2^x/ln(2)",
            "e^x": "e^x",
            "2^(-x)": "-2^(-x)/ln(2)",
            "sin(2*x + 1)": "-cos(2*x + 1)/2",
            "cosh(2*x)": "sinh(2*x)/2",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertAntiderivative(source, expected)

    def test_log_inverse_trig_and_abs_limits(self) -> None:
        cases = {
            "ln(x)": "x*ln(x) - x",
            "atan(x)": "x*atan(x) - ln(x^2 + 1)/2",
            "asin(x)": "x*asin(x) + sqrt(-x^2 + 1)",
            "acos(x)": "x*acos(x) - sqrt(-x^2 + 1)",
            "ln(2*x + 1)": "ln(2*x + 1)*(2*x + 1)/2 - x - 1/2",
            "atan(2*x)": "x*atan(2*x) - ln(4*x^2 + 1)/4",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                points = [0.23, 0.47, 0.73] if source.startswith(("asin", "acos")) else None
                self.assertAntiderivative(source, expected, points=points)

    def test_substitution(self) -> None:
        cases = {
            "2*x*cos(x^2)": "sin(x^2)",
            "x*exp(x^2)": "exp(x^2)/2",
            "exp(x^2)*x": "exp(x^2)/2",
            "x^3/(x^4 + 1)": "ln(x^4 + 1)/4",
            "1/(x*ln(x))": "ln(abs(ln(x)))",
            "sin(x)*cos(x)": "-cos(x)^2/2",
            "ln(x)/x": "ln(x)^2/2",
            "sin(x)/(1 + cos(x)^2)": "-atan(cos(x))",
            "1/(2*x + 3)": "ln(abs(2*x + 3))/2",
            "x/(x^2 + 1)": "ln(x^2 + 1)/2",
            "x/(x^2 + 2)": "ln(x^2 + 2)/2",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                points = [1.37, 1.93, 2.41, 3.17] if "ln(x)" in source else None
                self.assertAntiderivative(source, expected, points=points)

    def test_rational_functions_and_partial_fractions(self) -> None:
        exact_cases = {
            "1/(x^2 + 1)": "atan(x)",
            "x/(x^2 + 1)": "ln(x^2 + 1)/2",
            "1/(x + 1)": "ln(abs(x + 1))",
            "1/(x - 1)^2": "-1/(x - 1)",
            "x^2/(x + 1)": "x^2/2 - x + ln(abs(x + 1))",
            "(2*x + 1)/(x^2 + x + 1)": "ln(x^2 + x + 1)",
            "1/(x^2 + x + 1)": "2*atan((2*x + 1)/sqrt(3))/sqrt(3)",
            "1/(x^2 + 1)^2": "atan(x)/2 + x/(2*(x^2 + 1))",
            "x/(x^2 + 1)^2": "-1/(2*(x^2 + 1))",
            "1/(x^2*(x + 1))": "-ln(abs(x)) + ln(abs(x + 1)) - 1/x",
            "(x^2 - 1)/(x - 1)": "x^2/2 + x",
            "1/(x^2 - 1)": "ln(abs(x - 1))/2 - ln(abs(x + 1))/2",
            "1/(x^4 - 1)": "-atan(x)/2 + ln(abs(x - 1))/4 - ln(abs(x + 1))/4",
            "1/(x^3 + 1)": "atan((2*x - 1)/sqrt(3))/sqrt(3) + ln(abs(x + 1))/3 - ln(x^2 - x + 1)/6",
            "1/(x^4 + 4)": "atan(x - 1)/8 + atan(x + 1)/8 - ln(x^2 - 2*x + 2)/16 + ln(x^2 + 2*x + 2)/16",
        }
        for source, expected in exact_cases.items():
            with self.subTest(source=source):
                self.assertAntiderivative(source, expected)
        for source in ["(x + 1)^2/(x - 2)", "x^3/(x^2 + 1)", "1/(x^2 + 2*x + 5)"]:
            with self.subTest(source=source):
                self.assertAntiderivative(source)

    def test_integration_by_parts(self) -> None:
        cases = {
            "x*exp(x)": "x*exp(x) - exp(x)",
            "x^2*exp(x)": "x^2*exp(x) - 2*x*exp(x) + 2*exp(x)",
            "x*sin(x)": "-x*cos(x) + sin(x)",
            "x^2*sin(x)": "-x^2*cos(x) + 2*x*sin(x) + 2*cos(x)",
            "x^2*cos(x)": "x^2*sin(x) + 2*x*cos(x) - 2*sin(x)",
            "x^2*exp(2*x)": "x^2*exp(2*x)/2 - x*exp(2*x)/2 + exp(2*x)/4",
            "x*ln(x)": "x^2*ln(x)/2 - x^2/4",
            "x^2*ln(x)": "x^3*ln(x)/3 - x^3/9",
            "ln(x)^2": "x*ln(x)^2 - 2*x*ln(x) + 2*x",
            "x*ln(x)^2": "x^2*ln(x)^2/2 - x^2*ln(x)/2 + x^2/4",
            "x*atan(x)": "x^2*atan(x)/2 - x/2 + atan(x)/2",
            "x^2*atan(x)": "x^3*atan(x)/3 - x^2/6 + ln(x^2 + 1)/6",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertAntiderivative(source, expected)

    def test_exponential_trig_products_and_expansion(self) -> None:
        cases = {
            "exp(x)*sin(x)": "exp(x)*(-cos(x) + sin(x))/2",
            "exp(2*x)*cos(3*x + 1)": "exp(2*x)*(2*cos(3*x + 1) + 3*sin(3*x + 1))/13",
            "x*exp(x)*sin(x)": None,
            "x*cos(x)*exp(x)": None,
            "exp(x)*(sin(x) - cos(x))": None,
            "(sin(x) + cos(x))^2": "-cos(x)^2 + x",
            "x*(x + 1)*exp(x)": None,
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertAntiderivative(source, expected)

    def test_trigonometric_powers(self) -> None:
        cases = {
            "sin(x)^2": "-cos(x)*sin(x)/2 + x/2",
            "cos(x)^2": "cos(x)*sin(x)/2 + x/2",
            "sin(x)^3": "-cos(x)*sin(x)^2/3 - 2*cos(x)/3",
            "cos(x)^3": "cos(x)^2*sin(x)/3 + 2*sin(x)/3",
            "tan(x)^2": "-x + tan(x)",
            "tan(x)^3": "tan(x)^2/2 + ln(abs(cos(x)))",
            "1/cos(x)^2": "tan(x)",
            "sin(2*x)^2": None,
            "cos(2*x)^3": None,
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertAntiderivative(source, expected)

    def test_quadratic_radicals(self) -> None:
        cases = {
            "1/sqrt(1 - x^2)": "asin(x)",
            "sqrt(1 - x^2)": "x*sqrt(-x^2 + 1)/2 + asin(x)/2",
            "1/sqrt(1 + x^2)": "ln(x + sqrt(x^2 + 1))",
            "sqrt(1 + x^2)": "x*sqrt(x^2 + 1)/2 + ln(x + sqrt(x^2 + 1))/2",
            "1/sqrt(x^2 - 1)": "ln(abs(x + sqrt(x^2 - 1)))",
            "sqrt(x^2 - 1)": "x*sqrt(x^2 - 1)/2 - ln(abs(x + sqrt(x^2 - 1)))/2",
            "1/sqrt(4 - x^2)": "asin(x/2)",
            "sqrt(4 - x^2)": "x*sqrt(-x^2 + 4)/2 + 2*asin(x/2)",
            "1/sqrt(1 - 4*x^2)": "asin(2*x)/2",
            "sqrt(1 - 4*x^2)": "x*sqrt(-4*x^2 + 1)/2 + asin(2*x)/4",
            "sqrt(x^2 + 2*x + 2)": "(x + 1)*sqrt((x + 1)^2 + 1)/2 + ln(x + sqrt((x + 1)^2 + 1) + 1)/2",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertAntiderivative(source, expected)

    def test_reciprocal_trigonometric_rules(self) -> None:
        cases = {
            "1/sin(x)^2": "-cos(x)/sin(x)",
            "1/cos(x)^2": "tan(x)",
            "1/tan(x)": "ln(abs(sin(x)))",
            "1/sin(x)": "-ln(abs(sin(x))) + ln(abs(-cos(x) + 1))",
            "1/cos(x)": "-ln(abs(cos(x))) + ln(abs(sin(x) + 1))",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertAntiderivative(source, expected)

    def test_other_variables_and_linearity(self) -> None:
        expr = parse("2*x + 3*y")
        primitive = integrate(expr, "x")
        self.assertEqual(to_string(primitive), "x^2 + 3*x*y")
        self.assertEqual(simplify(Sub(diff(primitive, "x"), expr)), parse("0"))
        primitive_y = integrate(parse("y^2 + 2*y"), Symbol("y"))
        self.assertEqual(to_string(primitive_y), "y^3/3 + y^2")
        self.assertEqual(simplify(Sub(diff(primitive_y, "y"), parse("y^2 + 2*y"))), parse("0"))
        with_pi = integrate(parse("x + pi"), "x")
        self.assertEqual(to_string(with_pi), "x^2/2 + pi*x")
        self.assertEqual(simplify(Sub(diff(with_pi, "x"), parse("x + pi"))), parse("0"))

    def test_special_integral_b_symbolically(self) -> None:
        expr = parse("sin(x)/(1 + cos(x)^2)")
        primitive = integrate(expr, "x")
        self.assertEqual(to_string(primitive), "-atan(cos(x))")
        self.assertEqual(
            simplify(Sub(diff(primitive, "x"), expr)),
            parse("0"),
        )
        value = evaluate(primitive, {"x": math.pi / 2}) - evaluate(primitive, {"x": 0.0})
        self.assertAlmostEqual(value, math.pi / 4, places=15)

    def test_unsupported_integrals_raise_explicitly(self) -> None:
        unsupported = [
            "exp(x^2)",
            "sin(x)/x",
            "x^x",
            "1/ln(x)",
            "abs(x)",
            "sin(x^2)",
            "1/(x^5 + x + 1)",
            "1/(x^4 + 1)",
            "x*asin(x)",
            "1/(1 + cos(x)^2)",
            "sqrt(x^2)",
            "1/sqrt(x^2)",
            "exp(x)/x",
            "ln(x)*sin(x)",
            "sin(x) + exp(x^2)",
            "x*(-2)^x",
        ]
        for source in unsupported:
            with self.subTest(source=source):
                with self.assertRaises(IntegrationError) as context:
                    integrate(parse(source), "x")
                message = str(context.exception)
                self.assertIn("Cannot find a supported symbolic antiderivative", message)
                self.assertIn("x", message)

    def test_errors(self) -> None:
        with self.assertRaises(TypeError):
            integrate("x^2")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            integrate(parse("x^2"), "sin")


if __name__ == "__main__":
    unittest.main()
