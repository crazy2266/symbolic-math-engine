"""Command-line interface for symcalc."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from . import (
    SymCalcError,
    Symbol,
    bind,
    diff,
    evaluate,
    free_symbols,
    integrate,
    parse,
    quadrature,
    simplify,
    to_string,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="symcalc",
        description="Symbolic math engine using a custom AST (no eval).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    parse_parser = subparsers.add_parser("parse", help="parse and print an expression")
    parse_parser.add_argument("expression")

    simplify_parser = subparsers.add_parser("simplify", help="simplify an expression")
    simplify_parser.add_argument("expression")

    eval_parser = subparsers.add_parser("eval", help="evaluate an expression numerically")
    eval_parser.add_argument("expression")
    eval_parser.add_argument(
        "--var",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="bind a variable; VALUE may itself be an expression such as pi/2",
    )

    diff_parser = subparsers.add_parser("diff", help="differentiate symbolically")
    diff_parser.add_argument("expression")
    diff_parser.add_argument("--var", default="x", help="differentiation variable (default: x)")
    diff_parser.add_argument("--order", type=int, default=1, help="derivative order (default: 1)")

    integrate_parser = subparsers.add_parser("integrate", help="integrate symbolically (indefinite)")
    integrate_parser.add_argument("expression")
    integrate_parser.add_argument("--var", default="x", help="integration variable (default: x)")

    definite_parser = subparsers.add_parser("definite", help="numerical definite integral (adaptive Simpson)")
    definite_parser.add_argument("expression")
    definite_parser.add_argument("--var", default="x", help="integration variable (default: x)")
    definite_parser.add_argument("--a", required=True, help="lower bound expression, e.g. 0 or -pi/2")
    definite_parser.add_argument("--b", required=True, help="upper bound expression, e.g. pi/2")
    definite_parser.add_argument("--tol", type=float, default=1e-10, help="absolute tolerance (default: 1e-10)")
    definite_parser.add_argument("--max-depth", type=int, default=20, help="maximum subdivision depth (default: 20)")
    definite_parser.add_argument("--info", action="store_true", help="also print quadrature diagnostics")
    return parser


def _constant_value(source: str) -> float:
    expr = parse(source)
    if free_symbols(expr):
        names = ", ".join(sorted(free_symbols(expr)))
        raise ValueError(f"bound expression must be constant; found variable(s): {names}")
    return evaluate(expr, {})


def _parse_bindings(bindings: Sequence[str]) -> dict[str, float]:
    env: dict[str, float] = {}
    for item in bindings:
        if "=" not in item:
            raise ValueError(f"invalid --var binding {item!r}; expected NAME=VALUE")
        name, value_source = item.split("=", 1)
        name = name.strip()
        try:
            Symbol(name)
        except ValueError as exc:
            raise ValueError(f"invalid variable name in --var: {name!r}") from exc
        env[name] = evaluate(parse(value_source), env)
    return env


def _run(args: argparse.Namespace) -> int:
    if args.command == "parse":
        print(to_string(parse(args.expression)))
        return 0
    if args.command == "simplify":
        print(to_string(simplify(parse(args.expression))))
        return 0
    if args.command == "eval":
        env = _parse_bindings(args.var)
        value = evaluate(parse(args.expression), env)
        print(repr(value))
        return 0
    if args.command == "diff":
        result = diff(parse(args.expression), args.var, args.order)
        print(to_string(result))
        return 0
    if args.command == "integrate":
        result = integrate(parse(args.expression), args.var)
        print(f"{to_string(result)} + C")
        return 0
    if args.command == "definite":
        lower = _constant_value(args.a)
        upper = _constant_value(args.b)
        function = bind(parse(args.expression), args.var)
        result = quadrature(function, lower, upper, args.tol, args.max_depth)
        print(repr(result.value))
        if args.info:
            print(f"estimated_error: {result.estimated_error:.6e}")
            print(f"evaluations: {result.evaluations}")
            print(f"max_depth_used: {result.max_depth_used}")
        return 0
    raise ValueError(f"unknown command: {args.command}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (SymCalcError, ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
