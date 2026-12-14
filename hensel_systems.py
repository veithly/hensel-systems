"""Lift a simple root of a square integer polynomial system.

A polynomial maps exponent tuples to integer coefficients. For example,
{(2, 0): 1, (0, 1): -1} means x**2 - y. No external dependencies.
"""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from math import isqrt

__all__ = ["Step", "SingularJacobianError", "lift", "lift_steps"]

Polynomial = Mapping[tuple[int, ...], int]


@dataclass(frozen=True)
class Step:
    """A verified root modulo prime**digits, in canonical coordinates."""

    digits: int
    modulus: int
    root: tuple[int, ...]


class SingularJacobianError(ValueError):
    """The seed is not a simple root. There may be zero or many lifts."""


def _check_prime(p):
    if type(p) is not int or not 2 <= p <= 2**31 - 1:
        raise ValueError("p must be a prime integer in [2, 2**31-1]")
    if p == 2:
        return
    if p % 2 == 0 or any(p % d == 0 for d in range(3, isqrt(p) + 1, 2)):
        raise ValueError("p must be prime")


def _compile(poly, n):
    """Copy an input polynomial and differentiate it over the integers."""
    if not isinstance(poly, Mapping):
        raise TypeError("each equation must be a mapping")
    terms = []
    partials = [[] for _ in range(n)]
    for powers, coefficient in poly.items():
        if (not isinstance(powers, tuple) or len(powers) != n or
                any(type(e) is not int or e < 0 for e in powers)):
            raise ValueError("expected one nonnegative exponent per variable")
        if type(coefficient) is not int:
            raise ValueError("coefficients must be integers")
        if not coefficient:
            continue
        terms.append((coefficient, powers))
        for j, e in enumerate(powers):
            if e:
                derivative = powers[:j] + (e - 1,) + powers[j + 1:]
                partials[j].append((coefficient * e, derivative))
    return terms, partials


def _eval(terms, root, modulus):
    total = 0
    for coefficient, powers in terms:
        term = coefficient % modulus
        for x, e in zip(root, powers):
            if e:
                term = term * pow(x, e, modulus) % modulus
        total = (total + term) % modulus
    return total


def _solve(jacobian, root, rhs, m, p):
    """Solve J(root) h = rhs mod m = p**e by unit-pivot elimination."""
    rows = [[_eval(poly, root, m) for poly in row] + [b % m]
            for row, b in zip(jacobian, rhs)]
    for j in range(len(rows)):
        for i in range(j, len(rows)):
            if rows[i][j] % p:  # Nonzero alone is not enough modulo p**e.
                rows[i], rows[j] = rows[j], rows[i]
                break
        else:
            raise SingularJacobianError("Jacobian is singular modulo p")
        inv = pow(rows[j][j], -1, m)
        pivot = rows[j] = [v * inv % m for v in rows[j]]
        for i, row in enumerate(rows):
            factor = row[j]
            if i != j and factor:
                rows[i] = [(a - factor * b) % m for a, b in zip(row, pivot)]
    return tuple(row[-1] for row in rows)


def lift_steps(equations: Iterable[Polynomial], seed: Iterable[int],
               p: int, digits: int, *, method: str = "newton") -> Iterator[Step]:
    """Yield the seed and then each checked lift up to exactly p**digits.

    The seed is always interpreted modulo p. The methods 'digit' and
    'newton' increase precision by one and by doubling, respectively.
    Validation, including nonsingularity, runs on first iteration.
    """
    _check_prime(p)
    if type(digits) is not int or digits < 1:
        raise ValueError("digits must be a positive integer")
    if method not in ("digit", "newton"):
        raise ValueError("method must be 'digit' or 'newton'")
    seed = tuple(seed)
    equations = tuple(equations)
    n = len(seed)
    if not n or len(equations) != n:
        raise ValueError("need a nonempty square system")
    if any(type(x) is not int for x in seed):
        raise ValueError("seed coordinates must be integers")
    root = tuple(x % p for x in seed)
    polys, jacobian = zip(*(_compile(eq, n) for eq in equations))
    if any(_eval(f, root, p) for f in polys):
        raise ValueError("seed is not a root modulo p")
    _solve(jacobian, root, [0] * n, p, p)
    k, modulus = 1, p
    yield Step(k, modulus, root)
    while k < digits:
        e = 1 if method == "digit" else min(k, digits - k)
        m = p**e
        next_modulus = modulus * m
        # Integer polynomial Taylor terms of degree >= 2 in the increment
        # vanish modulo p**(k+e) because the increment is a multiple of p**k.
        residuals = [_eval(f, root, next_modulus) for f in polys]
        rhs = [-(v // modulus) for v in residuals]
        delta = _solve(jacobian, root, rhs, m, p)
        root = tuple(x + modulus * d for x, d in zip(root, delta))
        if any(_eval(f, root, next_modulus) for f in polys):
            raise ArithmeticError("lift failed its residual check")
        k, modulus = k + e, next_modulus
        yield Step(k, modulus, root)


def lift(equations: Iterable[Polynomial], seed: Iterable[int],
         p: int, digits: int, *, method: str = "newton") -> tuple[int, ...]:
    """Return the unique lift of the simple seed, reduced modulo p**digits."""
    for step in lift_steps(equations, seed, p, digits, method=method):
        pass
    return step.root
