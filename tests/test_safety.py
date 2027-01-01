"""Safety checks: no eval/exec, no third-party symbolic libraries."""

from __future__ import annotations

import pathlib
import re
import unittest
from unittest import mock

from symcalc import diff, evaluate, integrate, parse, simplify


class TestSafety(unittest.TestCase):
    def test_no_eval_exec_or_forbidden_libraries_in_package(self) -> None:
        package_dir = pathlib.Path(__file__).resolve().parent.parent / "symcalc"
        forbidden_patterns = {
            "builtin eval": re.compile(r"(?<![A-Za-z0-9_])eval\s*\("),
            "builtin exec": re.compile(r"(?<![A-Za-z0-9_])exec\s*\("),
            "__import__": re.compile(r"__import__\s*\("),
            "sympy": re.compile(r"\bsympy\b"),
            "numpy": re.compile(r"\bnumpy\b"),
            "scipy": re.compile(r"\bscipy\b"),
        }
        for path in sorted(package_dir.glob("*.py")):
            source = path.read_text(encoding="utf-8")
            for label, pattern in forbidden_patterns.items():
                with self.subTest(file=path.name, pattern=label):
                    self.assertIsNone(pattern.search(source), msg=f"{label} found in {path.name}")

    def test_operations_do_not_call_builtin_eval_or_exec(self) -> None:
        with mock.patch("builtins.eval", side_effect=AssertionError("eval must not be called")), mock.patch(
            "builtins.exec", side_effect=AssertionError("exec must not be called")
        ):
            expr = parse("x^3*sin(x) + sin(x)/(1 + cos(x)^2)")
            simplified = simplify(expr)
            derivative = diff(simplified, "x", 2)
            evaluate(derivative, {"x": 0.7})
            evaluate(simplified, {"x": 0.7})
            primitive = integrate(parse("sin(x)/(1 + cos(x)^2)"), "x")
            evaluate(primitive, {"x": 0.7})

    def test_malicious_inputs_raise_without_side_effects(self) -> None:
        from symcalc.errors import SymCalcError

        for source in [
            "__import__('os').system('echo pwned')",
            "eval('__import__(\"os\").getcwd()')",
            "exec('import os')",
            "open('/etc/passwd').read()",
            "(lambda: 1)()",
            "().__class__",
        ]:
            with self.subTest(source=source):
                with self.assertRaises(SymCalcError):
                    parse(source)


if __name__ == "__main__":
    unittest.main()
