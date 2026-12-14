"""Black-box tests. Expected values do not use the module's evaluators."""

from itertools import product
from math import prod
from random import Random
import unittest

from hensel_systems import SingularJacobianError, Step, lift, lift_steps


EXAMPLE = (
    {(1, 1): 1, (1, 0): 1, (0, 0): -11},
    {(1, 0): 1, (0, 2): -1, (0, 0): 6},
)


def evaluate(f, point):
    return sum(c * prod(x**e for x, e in zip(point, exp))
               for exp, c in f.items())


def brute_force(equations, seed, p, digits):
    modulus = p**digits
    box = [range(x % p, modulus, p) for x in seed]
    return [r for r in product(*box)
            if all(evaluate(f, r) % modulus == 0 for f in equations)]


class LiftTests(unittest.TestCase):
    def check_exhaustive(self, equations, seed, p, digits):
        solutions = brute_force(equations, seed, p, digits)
        self.assertEqual(len(solutions), 1)
        for method in ("digit", "newton"):
            self.assertEqual(lift(equations, seed, p, digits, method=method),
                             solutions[0])

    def test_readme(self):
        self.assertEqual(lift(EXAMPLE, (2, 1), 7, 6), (31705, 37073))
        self.assertEqual([s.digits for s in lift_steps(EXAMPLE, (2, 1), 7, 6)],
                         [1, 2, 4, 6])
        self.check_exhaustive(EXAMPLE, (2, 1), 7, 3)

    def test_nonlinear_systems_against_exhaustive_search(self):
        rng = Random(314159)
        for p, digits in [(2, 6), (3, 4), (7, 3), (11, 2)]:
            for case in range(12):
                # In coordinates X=x-a, Y=y-b the equations are
                # X + cXY + pu and Y + dX² + pv, so J at the seed is I.
                a, b, c, d, u, v = [rng.randrange(-13, 14) for _ in range(6)]
                f = {(1, 1): c, (1, 0): 1-c*b, (0, 1): -c*a,
                     (0, 0): c*a*b-a+p*u}
                g = {(0, 1): 1, (2, 0): d, (1, 0): -2*d*a,
                     (0, 0): d*a*a-b+p*v}
                equations = (f, g) if case % 2 else (g, f)
                with self.subTest(p=p, case=case):
                    self.check_exhaustive(equations, (a, b), p, digits)

    def test_three_variables_with_zero_seed(self):
        for p, digits in [(2, 4), (3, 3), (7, 2)]:
            eqs = (
                {(0, 1, 0): 2*p, (0, 0, 1): 1, (1, 1, 0): -2, (0, 0, 0): p},
                {(1, 0, 0): 1, (0, 0, 3): 1, (0, 0, 0): -3*p},
                {(0, 1, 0): 1, (1, 0, 2): 1, (0, 0, 0): 2*p},
            )
            self.check_exhaustive(eqs, (0, 0, 0), p, digits)

    def test_pivot_nonzero_but_not_invertible(self):
        eqs = ({(1, 0): 7, (0, 1): 1, (0, 0): -1},
               {(1, 0): 1, (0, 1): -2, (0, 0): -3})
        root = lift(eqs, (-2, 1), 7, 53)
        self.assertEqual(root, (pow(3, -1, 7**53), -4*pow(3, -1, 7**53) % 7**53))

    def test_large_precision_replay(self):
        for method in ("digit", "newton"):
            previous = None
            for step in lift_steps(EXAMPLE, (-12, 8), 7, 1301, method=method):
                k, m, (x, y) = step.digits, step.modulus, step.root
                self.assertEqual(m, 7**k)
                self.assertTrue(0 <= x < m and 0 <= y < m)
                self.assertEqual((x*y+x-11) % m, 0)
                self.assertEqual((x-y*y+6) % m, 0)
                if previous is None:
                    self.assertEqual(step, Step(1, 7, (2, 1)))
                else:
                    expected = previous.digits + 1 if method == "digit" else min(
                        2 * previous.digits, 1301)
                    self.assertEqual(k, expected)
                    self.assertEqual((x % previous.modulus, y % previous.modulus),
                                     previous.root)
                previous = step
            self.assertEqual(previous.digits, 1301)
            if method == "digit":
                reference = previous.root
            else:
                self.assertEqual(previous.root, reference)

    def test_binary_high_precision(self):
        # x² + x - 2 has both simple residue roots at p=2.
        f = ({(2,): 1, (1,): 1, (0,): -2},)
        self.assertEqual(lift(f, (0,), 2, 4097), (2**4097-2,))
        self.assertEqual(lift(f, (1,), 2, 4097), (1,))

    def test_integer_coefficients_and_inclusive_prime_limit(self):
        a = -(1 << 1200) + 17
        f = ({(1,): 1, (0,): -a, (4,): 0},)
        p = 2**31-1
        self.assertEqual(lift(f, (a,), p, 211), (a % p**211,))
        self.assertEqual(lift(f, (a,), p, 1), (a % p,))

    def test_no_mutable_aliases_after_first_step(self):
        eqs = [dict(f) for f in EXAMPLE]
        it = lift_steps(iter(eqs), iter((2, 1)), 7, 6)
        self.assertEqual(next(it), Step(1, 7, (2, 1)))
        eqs[0].clear()
        self.assertEqual(list(it)[-1].root, (31705, 37073))

    def test_singular_zero_or_multiple_lifts(self):
        for constant in (0, 3):
            f = ({(2,): 1, (0,): constant},)
            self.assertEqual(len(brute_force(f, (0,), 3, 2)),
                             3 if constant == 0 else 0)
            for digits in (1, 2):
                with self.assertRaises(SingularJacobianError):
                    lift(f, (0,), 3, digits)
        with self.assertRaises(SingularJacobianError):
            lift((EXAMPLE[0], EXAMPLE[0]), (2, 1), 7, 8)

    def test_invalid_inputs(self):
        for p in (True, 0, 1, -2, 4, 9, 341, 561, 2047, 2**31, 7.0):
            with self.assertRaises(ValueError):
                lift(EXAMPLE, (2, 1), p, 2)
        for digits in (False, -1, 0, 1.0):
            with self.assertRaises(ValueError):
                lift(EXAMPLE, (2, 1), 7, digits)
        for eqs, seed in [((), ()), (EXAMPLE, (2,)), (EXAMPLE, (2, 0)),
                          (EXAMPLE, (True, 1)), (({(1,): 0.5},), (0,)),
                          (({(-1,): 1},), (0,)), (({(1, 1): 1},), (0,)),
                          (({(True,): 1},), (0,)), (({1: 1},), (0,))]:
            with self.assertRaises(ValueError):
                lift(eqs, seed, 7, 2)
        with self.assertRaises(TypeError):
            lift(([1, 2],), (1,), 7, 2)
        with self.assertRaises(ValueError):
            lift(EXAMPLE, (2, 1), 7, 2, method="guess")


if __name__ == "__main__":
    unittest.main()
