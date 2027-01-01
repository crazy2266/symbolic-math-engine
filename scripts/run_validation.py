#!/usr/bin/env python3
"""Run the four special checks and write machine-readable validation reports."""

from __future__ import annotations

import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from symcalc import (  # noqa: E402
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
from tests.support import numerical_derivative, validate_random_derivatives  # noqa: E402


def run_special_a() -> dict:
    expr = parse("x^3*sin(x)")
    first = diff(expr, "x", 1)
    second = diff(expr, "x", 2)
    expected_first = parse("x^3*cos(x) + 3*x^2*sin(x)")
    expected_second = parse("-x^3*sin(x) + 6*x^2*cos(x) + 6*x*sin(x)")
    f = bind(expr, "x")
    d1 = bind(first, "x")
    d2 = bind(second, "x")
    points = [0.35, 1.1, 1.9, -0.8]
    checks = []
    for x in points:
        numeric_first = numerical_derivative(f, x)
        numeric_second = numerical_derivative(d1, x)
        checks.append(
            {
                "x": x,
                "first_symbolic": d1(x),
                "first_numeric": numeric_first,
                "first_abs_error": abs(d1(x) - numeric_first),
                "second_symbolic": d2(x),
                "second_numeric": numeric_second,
                "second_abs_error": abs(d2(x) - numeric_second),
            }
        )
    return {
        "expression": "x^3*sin(x)",
        "first_derivative": to_string(first),
        "second_derivative": to_string(second),
        "first_matches_expected_form": simplify(Sub(first, expected_first)) == parse("0"),
        "second_matches_expected_form": simplify(Sub(second, expected_second)) == parse("0"),
        "second_equals_derivative_of_first": second == diff(first, "x", 1),
        "max_first_finite_difference_error": max(check["first_abs_error"] for check in checks),
        "max_second_finite_difference_error": max(check["second_abs_error"] for check in checks),
        "numeric_checks": checks,
    }


def run_special_b() -> dict:
    integrand = parse("sin(x)/(1 + cos(x)^2)")
    primitive = integrate(integrand, "x")
    derivative = diff(primitive, "x")
    exact = math.pi / 4.0
    symbolic_value = evaluate(primitive, {"x": math.pi / 2.0}) - evaluate(primitive, {"x": 0.0})
    result = quadrature(bind(integrand, "x"), 0.0, math.pi / 2.0, tol=1e-12)
    return {
        "integrand": "sin(x)/(1 + cos(x)^2)",
        "bounds": [0.0, "pi/2"],
        "symbolic_antiderivative": to_string(primitive),
        "antiderivative_derivative_minus_integrand_is_zero": simplify(Sub(derivative, integrand)) == parse("0"),
        "symbolic_definite_value": symbolic_value,
        "exact_value": exact,
        "symbolic_abs_error": abs(symbolic_value - exact),
        "numeric_adaptive_simpson": {
            "value": result.value,
            "estimated_error": result.estimated_error,
            "evaluations": result.evaluations,
            "max_depth_used": result.max_depth_used,
            "tolerance": 1e-12,
            "abs_error_vs_pi_over_4": abs(result.value - exact),
        },
    }


def run_special_c(reports_dir: Path) -> dict:
    start = time.perf_counter()
    report = validate_random_derivatives(seed=20270101, count=100)
    elapsed = time.perf_counter() - start
    report["elapsed_seconds"] = elapsed
    (reports_dir / "random_derivative_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "seed": report["seed"],
        "requested": report["requested"],
        "generated": report["generated"],
        "generation_attempts": report["generation_attempts"],
        "rejected_before_derivative_check": report["rejected_before_derivative_check"],
        "method": report["method"],
        "step": report["step"],
        "tolerance": report["tolerance"],
        "summary": report["summary"],
        "elapsed_seconds": elapsed,
        "full_report": "reports/random_derivative_report.json",
    }


def run_special_d() -> dict:
    precedence_cases = {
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
    precedence_results = [
        {
            "expression": source,
            "expected": expected,
            "actual": evaluate(simplify(parse(source))),
            "passed": math.isclose(evaluate(simplify(parse(source))), expected, rel_tol=0.0, abs_tol=1e-12),
        }
        for source, expected in precedence_cases.items()
    ]

    parentheses_cases = {
        "(2 + 3) * (4 - 1)": 15.0,
        "((2 + 3) * 4 - 2) / 3": 6.0,
        "2 * (3 + (4 - 1) * 2)": 18.0,
        "(-(2 + 3)) ^ 2": 25.0,
        "-(-(-2))": -2.0,
    }
    parentheses_results = [
        {
            "expression": source,
            "expected": expected,
            "actual": evaluate(simplify(parse(source))),
            "passed": math.isclose(evaluate(simplify(parse(source))), expected, rel_tol=0.0, abs_tol=1e-12),
        }
        for source, expected in parentheses_cases.items()
    ]

    negative_results = [
        {"expression": "-3^2", "expected": -9.0, "actual": evaluate(simplify(parse("-3^2")))},
        {"expression": "(-3)^2", "expected": 9.0, "actual": evaluate(simplify(parse("(-3)^2")))},
        {"expression": "(-2)^-3", "expected": -0.125, "actual": evaluate(simplify(parse("(-2)^-3")))},
        {"expression": "-2 * -3", "expected": 6.0, "actual": evaluate(simplify(parse("-2 * -3")))},
        {
            "expression": "sin(-x) at x=0.4",
            "expected": -math.sin(0.4),
            "actual": evaluate(parse("sin(-x)"), {"x": 0.4}),
        },
        {
            "expression": "d/dx (-x^2)",
            "expected": "-2*x",
            "actual": to_string(diff(parse("-x^2"), "x")),
        },
        {
            "expression": "simplify ((-x)^2)",
            "expected": "x^2",
            "actual": to_string(simplify(parse("(-x)^2"))),
        },
    ]
    for item in negative_results:
        if isinstance(item["expected"], float):
            item["passed"] = math.isclose(item["actual"], item["expected"], rel_tol=0.0, abs_tol=1e-12)
        else:
            item["passed"] = item["actual"] == item["expected"]

    nested_results = [
        {
            "expression": "sin(cos(tan(x))) at x=0.4",
            "actual": evaluate(parse("sin(cos(tan(x)))"), {"x": 0.4}),
            "expected": math.sin(math.cos(math.tan(0.4))),
        },
        {
            "expression": "exp(ln(x^2 + 1)) simplified",
            "actual": to_string(simplify(parse("exp(ln(x^2 + 1))"))),
            "expected": "x^2 + 1",
        },
        {
            "expression": "ln(exp(x)) simplified",
            "actual": to_string(simplify(parse("ln(exp(x))"))),
            "expected": "x",
        },
        {
            "expression": "sqrt(abs(x^2 - 1)) at x=2",
            "actual": evaluate(parse("sqrt(abs(x^2 - 1))"), {"x": 2.0}),
            "expected": math.sqrt(3.0),
        },
        {
            "expression": "sin(cos(exp(atan(x^2 + 1)))) at x=0.3",
            "actual": evaluate(parse("sin(cos(exp(atan(x^2 + 1))))"), {"x": 0.3}),
            "expected": math.sin(math.cos(math.exp(math.atan(0.3**2 + 1)))),
        },
    ]
    for item in nested_results:
        if isinstance(item["expected"], float):
            item["passed"] = math.isclose(item["actual"], item["expected"], rel_tol=0.0, abs_tol=1e-12)
        else:
            item["passed"] = item["actual"] == item["expected"]

    exception_specs = [
        ("empty input", "parse", "", ParseError),
        ("unmatched parenthesis", "parse", "(x + 1", ParseError),
        ("unknown function", "parse", "foo(x)", ParseError),
        ("function without parentheses", "parse", "sin x", ParseError),
        ("invalid character", "parse", "x @ 2", LexError),
        ("unbound variable", "evaluate", "x + 1", EvaluationError),
        ("division by zero", "evaluate", "1/0", EvaluationError),
        ("real-domain error", "evaluate", "sqrt(-1)", DomainError),
        ("overflow", "evaluate", "exp(1000)", EvaluationError),
        ("negative base with variable exponent", "diff", "(-2)^x", DifferentiationError),
        ("unsupported integral e^(x^2)", "integrate", "exp(x^2)", IntegrationError),
        ("unsupported integral sin(x)/x", "integrate", "sin(x)/x", IntegrationError),
        ("unsupported integral |x|", "integrate", "abs(x)", IntegrationError),
    ]
    exception_results = []
    for label, operation, source, expected_error in exception_specs:
        raised = None
        try:
            expr = parse(source)
            if operation == "evaluate":
                evaluate(expr)
            elif operation == "diff":
                diff(expr, "x")
            elif operation == "integrate":
                integrate(expr, "x")
            elif operation == "parse":
                pass
        except Exception as exc:  # noqa: BLE001 - checking the concrete exception type
            raised = exc
        exception_results.append(
            {
                "label": label,
                "operation": operation,
                "source": source,
                "expected_error": expected_error.__name__,
                "actual_error": type(raised).__name__ if raised is not None else None,
                "passed": isinstance(raised, expected_error),
            }
        )
    quadrature_raised = None
    try:
        quadrature(lambda x: math.sin(50.0 * x), 0.0, 1.0, tol=1e-12, max_depth=1)
    except Exception as exc:  # noqa: BLE001
        quadrature_raised = exc
    exception_results.append(
        {
            "label": "non-convergent adaptive Simpson",
            "operation": "quadrature",
            "source": "sin(50*x), max_depth=1, tol=1e-12",
            "expected_error": NumericalIntegrationError.__name__,
            "actual_error": type(quadrature_raised).__name__ if quadrature_raised is not None else None,
            "passed": isinstance(quadrature_raised, NumericalIntegrationError),
        }
    )

    groups = {
        "precedence": precedence_results,
        "parentheses": parentheses_results,
        "negatives": negative_results,
        "nested_functions": nested_results,
        "exceptions": exception_results,
    }
    total = sum(len(items) for items in groups.values())
    passed = sum(1 for items in groups.values() for item in items if item["passed"])
    return {
        "groups": groups,
        "total_checks": total,
        "passed_checks": passed,
        "all_passed": passed == total,
    }


def main() -> int:
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    special_a = run_special_a()
    special_b = run_special_b()
    special_c = run_special_c(reports_dir)
    special_d = run_special_d()
    all_passed = (
        special_a["first_matches_expected_form"]
        and special_a["second_matches_expected_form"]
        and special_a["second_equals_derivative_of_first"]
        and special_b["antiderivative_derivative_minus_integrand_is_zero"]
        and special_c["summary"]["failed"] == 0
        and special_c["generated"] == 100
        and special_d["all_passed"]
    )
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "special_a": special_a,
        "special_b": special_b,
        "special_c": special_c,
        "special_d": special_d,
        "all_passed": all_passed,
    }
    (reports_dir / "special_checks.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("Special A: d/dx x^3*sin(x)")
    print(f"  first  = {special_a['first_derivative']}")
    print(f"  second = {special_a['second_derivative']}")
    print(
        "  max finite-difference errors: "
        f"first={special_a['max_first_finite_difference_error']:.3e}, "
        f"second={special_a['max_second_finite_difference_error']:.3e}"
    )
    print("Special B: integral_0^(pi/2) sin(x)/(1+cos(x)^2) dx")
    print(f"  symbolic antiderivative = {special_b['symbolic_antiderivative']}")
    print(f"  symbolic definite value = {special_b['symbolic_definite_value']!r}")
    numeric = special_b["numeric_adaptive_simpson"]
    print(
        f"  adaptive Simpson value = {numeric['value']!r}, "
        f"|error vs pi/4| = {numeric['abs_error_vs_pi_over_4']:.3e}, "
        f"evaluations = {numeric['evaluations']}, max_depth_used = {numeric['max_depth_used']}"
    )
    print("Special C: random expressions")
    print(
        f"  {special_c['summary']['passed']}/{special_c['requested']} passed, "
        f"points = {special_c['summary']['points_checked']}, "
        f"max_abs_error = {special_c['summary']['max_abs_error']:.3e}, "
        f"max_rel_error = {special_c['summary']['max_rel_error']:.3e}, "
        f"elapsed = {special_c['elapsed_seconds']:.2f}s"
    )
    print("Special D: precedence, parentheses, negatives, nested functions, exceptions")
    print(f"  {special_d['passed_checks']}/{special_d['total_checks']} checks passed")
    print(f"All special checks passed: {all_passed}")
    print(f"Reports written under {reports_dir}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
