"""Command-line interface tests (run in a subprocess)."""

from __future__ import annotations

import math
import pathlib
import subprocess
import sys
import unittest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent


def run_cli(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "symcalc", *arguments],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


class TestCLI(unittest.TestCase):
    def test_parse_and_simplify(self) -> None:
        parsed = run_cli("parse", "2 + 3 * 4")
        self.assertEqual(parsed.returncode, 0, parsed.stderr)
        self.assertEqual(parsed.stdout.strip(), "2 + 3*4")

        simplified = run_cli("simplify", "x + x + 2")
        self.assertEqual(simplified.returncode, 0, simplified.stderr)
        self.assertEqual(simplified.stdout.strip(), "2*x + 2")

    def test_eval(self) -> None:
        result = run_cli("eval", "x^2 + 1", "--var", "x=3")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(float(result.stdout.strip()), 10.0)

        chained = run_cli("eval", "x + y", "--var", "x=pi/2", "--var", "y=x")
        self.assertEqual(chained.returncode, 0, chained.stderr)
        self.assertAlmostEqual(float(chained.stdout.strip()), math.pi, places=12)

        missing = run_cli("eval", "x + 1")
        self.assertEqual(missing.returncode, 2)
        self.assertIn("Unbound variable", missing.stderr)

        bad_binding = run_cli("eval", "x", "--var", "bad")
        self.assertEqual(bad_binding.returncode, 2)
        self.assertIn("NAME=VALUE", bad_binding.stderr)

    def test_diff(self) -> None:
        first = run_cli("diff", "x^3*sin(x)")
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(first.stdout.strip(), "x^3*cos(x) + 3*x^2*sin(x)")

        second = run_cli("diff", "x^3*sin(x)", "--order", "2")
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(second.stdout.strip(), "-x^3*sin(x) + 6*x^2*cos(x) + 6*x*sin(x)")

        with_var = run_cli("diff", "y^2", "--var", "y")
        self.assertEqual(with_var.returncode, 0, with_var.stderr)
        self.assertEqual(with_var.stdout.strip(), "2*y")

    def test_integrate(self) -> None:
        result = run_cli("integrate", "sin(x)/(1 + cos(x)^2)")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "-atan(cos(x)) + C")

        unsupported = run_cli("integrate", "exp(x^2)")
        self.assertEqual(unsupported.returncode, 2)
        self.assertEqual(unsupported.stdout, "")
        self.assertIn("Cannot find a supported symbolic antiderivative", unsupported.stderr)

    def test_definite(self) -> None:
        result = run_cli("definite", "sin(x)/(1 + cos(x)^2)", "--a", "0", "--b", "pi/2", "--tol", "1e-12")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertAlmostEqual(float(result.stdout.strip()), math.pi / 4, delta=1e-11)

        info = run_cli(
            "definite",
            "x^2",
            "--a",
            "0",
            "--b",
            "1",
            "--tol",
            "1e-12",
            "--info",
        )
        self.assertEqual(info.returncode, 0, info.stderr)
        lines = info.stdout.strip().splitlines()
        self.assertAlmostEqual(float(lines[0]), 1 / 3, places=11)
        self.assertTrue(any(line.startswith("evaluations:") for line in lines))
        self.assertTrue(any(line.startswith("estimated_error:") for line in lines))

        bad_bound = run_cli("definite", "x^2", "--a", "y", "--b", "1")
        self.assertEqual(bad_bound.returncode, 2)
        self.assertIn("bound expression must be constant", bad_bound.stderr)

    def test_error_handling(self) -> None:
        syntax = run_cli("simplify", "sin(")
        self.assertEqual(syntax.returncode, 2)
        self.assertEqual(syntax.stdout, "")
        self.assertIn("error:", syntax.stderr)

        bad_var = run_cli("diff", "x^2", "--var", "sin")
        self.assertEqual(bad_var.returncode, 2)
        self.assertIn("error:", bad_var.stderr)

        zero_division = run_cli("simplify", "1/0")
        self.assertEqual(zero_division.returncode, 2)
        self.assertIn("Division by zero", zero_division.stderr)


if __name__ == "__main__":
    unittest.main()
