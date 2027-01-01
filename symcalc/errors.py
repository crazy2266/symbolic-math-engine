"""Exception hierarchy for the symbolic math engine."""

from __future__ import annotations


class SymCalcError(Exception):
    """Base class for all errors raised by symcalc."""


class LexError(SymCalcError):
    """Raised when the input contains an invalid token."""


class ParseError(SymCalcError):
    """Raised when tokens do not form a valid expression."""


class EvaluationError(SymCalcError):
    """Raised when an AST cannot be evaluated over the reals."""


class DomainError(EvaluationError):
    """Raised when a function or power is applied outside its real domain."""


class DifferentiationError(SymCalcError):
    """Raised when a derivative is not supported by the engine."""


class IntegrationError(SymCalcError):
    """Raised when no symbolic antiderivative can be found."""


class NumericalIntegrationError(SymCalcError):
    """Raised when adaptive Simpson quadrature cannot meet its tolerance."""
