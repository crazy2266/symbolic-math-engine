"""Tokenizer for mathematical expressions."""

from __future__ import annotations

from dataclasses import dataclass

from .errors import LexError

MAX_INPUT_LENGTH = 10_000
MAX_TOKENS = 5_000

_SINGLE_CHAR_TOKENS = {
    "+": "PLUS",
    "-": "MINUS",
    "*": "STAR",
    "/": "SLASH",
    "^": "POW",
    "(": "LPAREN",
    ")": "RPAREN",
    ",": "COMMA",
}


@dataclass(frozen=True, slots=True)
class Token:
    kind: str
    value: str
    position: int

    def describe(self) -> str:
        if self.kind == "EOF":
            return "end of input"
        return f"'{self.value}' at position {self.position}"


def _is_digit(char: str) -> bool:
    return "0" <= char <= "9"


def tokenize(source: str) -> list[Token]:
    """Convert source text into a token list ending with an EOF token."""
    if not isinstance(source, str):
        raise TypeError("Expression source must be a string")
    if len(source) > MAX_INPUT_LENGTH:
        raise LexError(f"Expression is too long (limit {MAX_INPUT_LENGTH} characters)")

    tokens: list[Token] = []
    index = 0
    length = len(source)

    def emit(kind: str, value: str, position: int) -> None:
        if len(tokens) >= MAX_TOKENS:
            raise LexError(f"Expression has too many tokens (limit {MAX_TOKENS})")
        tokens.append(Token(kind, value, position))

    while index < length:
        char = source[index]
        if char.isspace():
            index += 1
            continue

        start = index
        if _is_digit(char) or (char == "." and index + 1 < length and _is_digit(source[index + 1])):
            if char == ".":
                index += 1
                while index < length and _is_digit(source[index]):
                    index += 1
            else:
                while index < length and _is_digit(source[index]):
                    index += 1
                if index < length and source[index] == ".":
                    index += 1
                    while index < length and _is_digit(source[index]):
                        index += 1

            if index < length and source[index] in "eE":
                exponent_index = index + 1
                if exponent_index < length and source[exponent_index] in "+-":
                    exponent_index += 1
                if exponent_index < length and _is_digit(source[exponent_index]):
                    index = exponent_index
                    while index < length and _is_digit(source[index]):
                        index += 1
            emit("NUMBER", source[start:index], start + 1)
            continue

        if char.isascii() and (char.isalpha() or char == "_"):
            index += 1
            while index < length:
                nxt = source[index]
                if nxt.isascii() and (nxt.isalnum() or nxt == "_"):
                    index += 1
                else:
                    break
            emit("IDENT", source[start:index], start + 1)
            continue

        if char == "*" and index + 1 < length and source[index + 1] == "*":
            emit("POW", "**", start + 1)
            index += 2
            continue

        kind = _SINGLE_CHAR_TOKENS.get(char)
        if kind is not None:
            emit(kind, char, start + 1)
            index += 1
            continue

        raise LexError(f"Unexpected character {char!r} at position {start + 1}")

    tokens.append(Token("EOF", "", length + 1))
    return tokens
