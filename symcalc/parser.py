"""Recursive-descent parser producing the engine's own AST.

Grammar (lowest to highest precedence)::

    expression := term (('+' | '-') term)*
    term       := unary (('*' | '/') unary | implicit_factor)*
    unary      := ('+' | '-') unary | power
    power      := primary (('^' | '**') unary)?
    primary    := NUMBER
                | IDENT '(' expression ')'
                | CONSTANT
                | SYMBOL
                | '(' expression ')'

Implicit multiplication (for example ``2x``, ``2(x + 1)`` and
``(x + 1)(x - 1)``) is accepted at the same precedence as ``*`` and ``/``.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from fractions import Fraction

from .ast import (
    CONSTANT_NAMES,
    FUNCTION_NAMES,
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
)
from .errors import LexError, ParseError
from .lexer import Token, tokenize

MAX_NESTING = 200


class Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self._tokens = tokens
        self._index = 0
        self._depth = 0

    def _peek(self) -> Token:
        return self._tokens[self._index]

    def _advance(self) -> Token:
        token = self._tokens[self._index]
        if token.kind != "EOF":
            self._index += 1
        return token

    def _match(self, kind: str) -> Token | None:
        if self._peek().kind == kind:
            return self._advance()
        return None

    def _expect(self, kind: str, label: str) -> Token:
        token = self._peek()
        if token.kind != kind:
            raise ParseError(f"Expected '{label}' at position {token.position}, found {token.describe()}")
        return self._advance()

    def parse(self) -> Expr:
        if self._peek().kind == "EOF":
            raise ParseError("Empty expression")
        expr = self._parse_expression()
        token = self._peek()
        if token.kind != "EOF":
            raise ParseError(f"Unexpected token {token.describe()}")
        return expr

    def _parse_expression(self) -> Expr:
        node = self._parse_term()
        while True:
            token = self._peek()
            if token.kind == "PLUS":
                self._advance()
                node = Add(node, self._parse_term())
            elif token.kind == "MINUS":
                self._advance()
                node = Sub(node, self._parse_term())
            else:
                return node

    def _parse_term(self) -> Expr:
        node = self._parse_unary()
        while True:
            token = self._peek()
            if token.kind == "STAR":
                self._advance()
                node = Mul(node, self._parse_unary())
            elif token.kind == "SLASH":
                self._advance()
                node = Div(node, self._parse_unary())
            elif token.kind in ("IDENT", "LPAREN"):
                node = Mul(node, self._parse_unary())
            else:
                return node

    def _parse_unary(self) -> Expr:
        self._depth += 1
        if self._depth > MAX_NESTING:
            self._depth -= 1
            raise ParseError(f"Expression nesting is too deep (limit {MAX_NESTING})")
        try:
            token = self._peek()
            if token.kind == "PLUS":
                self._advance()
                return self._parse_unary()
            if token.kind == "MINUS":
                self._advance()
                return Neg(self._parse_unary())
            return self._parse_power()
        finally:
            self._depth -= 1

    def _parse_power(self) -> Expr:
        base = self._parse_primary()
        if self._match("POW") is not None:
            exponent = self._parse_unary()
            return Pow(base, exponent)
        return base

    def _parse_primary(self) -> Expr:
        token = self._peek()
        if token.kind == "NUMBER":
            self._advance()
            lowered = token.value.lower()
            if "e" in lowered:
                exponent_text = lowered.split("e", 1)[1]
                try:
                    exponent_value = int(exponent_text)
                except ValueError as exc:
                    raise ParseError(
                        f"Invalid numeric literal {token.value!r} at position {token.position}"
                    ) from exc
                if abs(exponent_value) > 10_000:
                    raise ParseError(
                        f"Numeric literal exponent is too large at position {token.position} (limit 10000)"
                    )
            try:
                value = Fraction(Decimal(token.value))
            except (InvalidOperation, ValueError) as exc:
                raise ParseError(f"Invalid numeric literal {token.value!r} at position {token.position}") from exc
            return Number(value)

        if token.kind == "IDENT":
            self._advance()
            name = token.value
            if self._peek().kind == "LPAREN":
                if name not in FUNCTION_NAMES:
                    raise ParseError(f"Unknown function '{name}' at position {token.position}")
                self._advance()
                if self._peek().kind == "RPAREN":
                    raise ParseError(f"Function '{name}' requires an argument at position {token.position}")
                argument = self._parse_expression()
                if self._peek().kind == "COMMA":
                    comma = self._peek()
                    raise ParseError(
                        f"Function '{name}' takes exactly one argument; unexpected ',' at position {comma.position}"
                    )
                self._expect("RPAREN", ")")
                if name == "sqrt":
                    return Pow(argument, Number(Fraction(1, 2)))
                if name == "log":
                    return Func("ln", argument)
                return Func(name, argument)
            if name in FUNCTION_NAMES:
                raise ParseError(f"Function '{name}' requires parentheses at position {token.position}")
            if name in CONSTANT_NAMES:
                return Constant(name)
            return Symbol(name)

        if token.kind == "LPAREN":
            self._advance()
            if self._peek().kind == "RPAREN":
                raise ParseError(f"Empty parentheses at position {token.position}")
            expr = self._parse_expression()
            self._expect("RPAREN", ")")
            return expr

        raise ParseError(f"Expected an expression at position {token.position}, found {token.describe()}")


def parse(source: str) -> Expr:
    """Parse source text into an immutable AST without using ``eval``."""
    tokens = tokenize(source)
    parser = Parser(tokens)
    try:
        return parser.parse()
    except RecursionError as exc:
        raise ParseError("Expression nesting is too deep") from exc
