"""Physical regression checks: run python -m unittest discover -s tests -v."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import clean_gap_fss as c
import numpy as np
from scipy.integrate import quad


class PhysicsTests(unittest.TestCase):
    def test_four_by_four_known_spectrum(self):
        h = c.normal_matrix(4)
        np.testing.assert_array_equal(np.diag(h), np.zeros(16))
        np.testing.assert_array_equal(np.sum(h != 0, axis=1), np.full(16, 4))
        expected = np.repeat([-4, -2, 0, 2, 4], [1, 4, 6, 4, 1])
        np.testing.assert_allclose(np.linalg.eigvalsh(h), expected, atol=5e-14)

    def test_atomic_limit_fixes_gap_factor(self):
        # For independent sites with xi=0: E=+/-Delta, u*v=1/2,
        # so the nonzero T=0 self-consistent solution is exactly Delta=U/2.
        U = 1.7
        h = np.zeros((3, 3))
        delta, E, u, v, _ = c.solve_gap(h, U)
        np.testing.assert_allclose(delta, U / 2, atol=2e-9)
        np.testing.assert_allclose(E, [-U/2]*3 + [U/2]*3, atol=2e-9)
        plus = E > 0
        np.testing.assert_allclose(c.gap_rhs(E, u, v, U),
                                   U * np.sum(u[:, plus] * v[:, plus], axis=1), atol=1e-13)

    def test_noninteracting_solution_is_exactly_zero(self):
        h = c.normal_matrix(4)
        delta, E, u, v, history = c.solve_gap(h, 0)
        np.testing.assert_array_equal(delta, np.zeros(16))
        self.assertEqual(len(history), 1)
        self.assertTrue(c.numerical_checks(h, delta, E, u, v, 0)["passed"])

    def test_real_space_scf_matches_independent_bcs(self):
        for L, U in ((4, 0.5), (6, 1.0), (8, 3.0)):
            with self.subTest(L=L, U=U):
                h = c.normal_matrix(L)
                delta, E, u, v, _ = c.solve_gap(h, U)
                checks = c.numerical_checks(h, delta, E, u, v, U)
                self.assertTrue(checks["passed"], checks)

    def test_spatially_perturbed_start_recovers_uniform_branch(self):
        h = c.normal_matrix(4)
        initial = 0.3 * (1 + 0.02 * np.cos(np.arange(16)))
        delta, E, u, v, _ = c.solve_gap(h, 2.0, initial=initial)
        np.testing.assert_allclose(delta, c.finite_bcs_gap(4, 2), atol=2e-8)
        self.assertTrue(c.numerical_checks(h, delta, E, u, v, 2)["passed"])

    def test_basis_permutation_changes_no_physics(self):
        h = c.normal_matrix(4)
        order = np.random.default_rng(17).permutation(16)
        hp = h[np.ix_(order, order)]
        delta, E, u, v, _ = c.solve_gap(hp, 1)
        self.assertTrue(c.numerical_checks(hp, delta, E, u, v, 1)["passed"])

    def test_exact_shell_count(self):
        for L in (4, 6, 8, 12, 16, 24, 32):
            self.assertEqual(np.count_nonzero(c.momentum_energies(L) == 0), 2 * L - 2)

    def test_bulk_normal_dos_moments(self):
        zeroth = 2 * quad(c.square_dos_positive, 0, 4, epsabs=1e-11)[0]
        second = 2 * quad(lambda e: e**2 * c.square_dos_positive(e), 0, 4, epsabs=1e-11)[0]
        self.assertAlmostEqual(zeroth, 1, places=10)
        self.assertAlmostEqual(second, 4, places=10)

    def test_bulk_weak_coupling_asymptote(self):
        # Independent analytic asymptote: Langmann & Lenells, Theorem 1.1.
        U = 0.25
        self.assertLess(abs(c.bulk_bcs_gap(U) / c.weak_coupling_gap(U) - 1), 2e-7)

    def test_inverse_size_fit_recovers_known_intercept(self):
        sizes = np.array([8, 12, 16, 24, 32])
        fit = c.inverse_L_fit(sizes, 0.23 + 0.81 / sizes)
        self.assertAlmostEqual(fit["delta_infinity_fit"], 0.23, places=12)
        self.assertAlmostEqual(fit["coefficient"], 0.81, places=12)


if __name__ == "__main__":
    unittest.main()
