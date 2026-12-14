# Hensel Systems

Lift a simple modular root of a square system of integer polynomials to
a specified prime power. This single-file Python module computes the Jacobian
from the polynomials, solves for each correction, and checks every new root.
It uses only the Python standard library (3.9+).

Copy `hensel_systems.py` next to your code. For example, solve
`xy + x = 11` and `x - y² = -6` modulo `7**6`, starting from `(2, 1)`
modulo 7:

```python
from hensel_systems import lift, lift_steps

equations = [
    {(1, 1): 1, (1, 0): 1, (0, 0): -11},
    {(1, 0): 1, (0, 2): -1, (0, 0): 6},
]

x, y = lift(equations, (2, 1), p=7, digits=6)
assert (x, y) == (31705, 37073)
assert (x*y + x - 11) % 7**6 == 0
assert (x - y*y + 6) % 7**6 == 0

steps = list(lift_steps(equations, (2, 1), p=7, digits=6))
assert [s.digits for s in steps] == [1, 2, 4, 6]
assert steps[-1].modulus == 117649
assert steps[-1].root == (x, y)
```

## Inputs and results

Both functions take `(equations, seed, p, digits, *, method="newton")`.

- Supply **n equations in n variables**, with n positive. Each equation
  is a mapping from an n-tuple of nonnegative exponents to its integer
  coefficient; the polynomial is set equal to zero. For one variable,
  `{(2,): 1, (0,): -2}` means x² − 2. The empty mapping is zero.
- The seed has n integer coordinates and is reduced modulo p, even if
  supplied at higher precision. The seed must be a root modulo p, and
  its Jacobian must be invertible modulo p. The solution is unique **in
  this residue class**, not necessarily among all roots.
- `p` is prime, checked by trial division in the inclusive range 2 through
  `2**31 - 1`. `digits` is the positive exponent of p, not a decimal
  precision. Numeric inputs must be built-in integers, not booleans or floats.
- `method="newton"` doubles the exponent at each step, clipping the last
  step to exactly `digits`. `method="digit"` adds one digit per step.
  `lift` returns an n-tuple with each coordinate in `[0, p**digits)`.
- `lift_steps` is a generator. Validation and input copying happen on
  first iteration. It yields immutable `Step(digits, modulus, root)`
  records starting at precision 1. For `digits=1`, it yields only the
  validated, normalized seed. You can stop iteration early.

An invalid prime, precision, method, system shape, numeric input or non-root
seed raises `ValueError`. A non-iterable system or seed, or an equation
that is not a mapping, raises `TypeError`. A singular Jacobian at a root
raises `SingularJacobianError` (a `ValueError` subclass), even at one
digit. Singular seeds can have no lift or several; this library does not
search those branches. A failed internal residual check raises
`ArithmeticError` rather than returning an unchecked result.

## Why the correction works

Suppose `F(r) = 0 mod p**k`. Choose `1 <= e <= k`. For the update
`r' = r + p**k h`, all Taylor terms of order at least two vanish modulo
`p**(k+e)`. It therefore suffices to solve

```text
J(r) h = -F(r) / p**k   (mod p**e).
```

Computing each residual modulo `p**(k+e)` before the exact division
preserves this right-hand side modulo `p**e`. The Jacobian stays
invertible modulo p because the seed residue never changes. Gaussian
elimination chooses **unit** pivots, not just nonzero ones: modulo a
prime power a nonzero multiple of p cannot be inverted. This gives one
correction modulo `p**e` and hence one lift at each precision.

This is meant for small dense systems with sparse polynomial input.
Each stage uses a dense n-by-n linear solve: cubic in n in modular
operations, with costs increasing with precision. There is no automatic
work limit; choose the dimension and digit count accordingly.

## Tests

Run `python3 -B -m unittest -v`. The suite compares both methods against
exhaustive search on 52 small systems, independently replays residuals and
compatible prefixes through 1,301 base-7 digits, and exercises the binary
case through 4,097 digits. It also checks singular seeds, non-unit pivots,
input validation, and one-shot iterables.

MIT licensed. See [LICENSE](LICENSE).
