import unittest

import numpy as np

from frechet_coefficient.metrics import calculate_mean_cov, frechet_coefficient, frechet_distance, hellinger_distance


def _old_frechet_coefficient(mean1, cov1, mean2, cov2):
    """Formula of versions <= 2.0.14 (default-cutoff pinv on the complex covariance)."""
    cov1, cov2 = np.array(cov1, dtype=np.complex128), np.array(cov2, dtype=np.complex128)
    k = mean1.size
    diff_of_mu = mean1 - mean2
    sum_of_sigma = cov1 + cov2
    d = (diff_of_mu @ np.linalg.pinv(sum_of_sigma / 2.0) @ diff_of_mu) / (2 * k)
    a = np.exp(-np.real(d))
    eig = np.linalg.eigvals(cov1 @ cov2)
    c = 2.0 * np.sum(np.sqrt(eig)) / np.trace(sum_of_sigma)
    return float(a * np.real(c))


def _old_frechet_distance(mean1, cov1, mean2, cov2):
    cov1, cov2 = np.array(cov1, dtype=np.complex128), np.array(cov2, dtype=np.complex128)
    a = np.linalg.norm(mean1 - mean2) ** 2
    eig = np.linalg.eigvals(cov1 @ cov2)
    return float(a + np.real(np.trace(cov1 + cov2) - 2 * np.sum(np.sqrt(eig))))


def _old_hellinger_distance(mean1, cov1, mean2, cov2):
    cov1, cov2 = np.array(cov1, dtype=np.complex128), np.array(cov2, dtype=np.complex128)
    sum_of_sigma = cov1 + cov2
    term1 = (np.linalg.det(cov1) ** 0.25 * np.linalg.det(cov2) ** 0.25) / (np.linalg.det(sum_of_sigma / 2) ** 0.5 + 1e-7)
    term2 = (mean1 - mean2) @ np.linalg.pinv(sum_of_sigma / 2) @ (mean1 - mean2) * 0.125
    return float(1 - np.real(term1) * np.real(np.exp(-term2)))


class TestMetricNumerics(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(12345)
        # well-conditioned: more samples than features
        a = rng.normal(size=(16, 16)) / 4
        x = rng.normal(size=(500, 16)) @ a
        y = 1.2 * rng.normal(size=(500, 16)) @ a + 0.1
        self.full = calculate_mean_cov(x) + calculate_mean_cov(y)
        # rank-deficient: fewer samples than features (FV-like dimension)
        x = rng.normal(size=(40, 511))
        y = rng.normal(size=(40, 511)) + 0.05
        self.deficient = calculate_mean_cov(x) + calculate_mean_cov(y)

    def test_fc_rank_deficient_is_finite_and_bounded(self):
        fc = frechet_coefficient(*self.deficient)
        self.assertIsInstance(fc, float)
        self.assertTrue(np.isfinite(fc))
        self.assertGreaterEqual(fc, 0.0)
        self.assertLessEqual(fc, 1.0)

    def test_hd_rank_deficient_is_finite(self):
        hd = hellinger_distance(*self.deficient)
        self.assertIsInstance(hd, float)
        self.assertTrue(np.isfinite(hd))

    def test_fc_full_rank_unchanged(self):
        self.assertAlmostEqual(frechet_coefficient(*self.full), _old_frechet_coefficient(*self.full), delta=1e-10)

    def test_fd_full_rank_unchanged(self):
        self.assertAlmostEqual(frechet_distance(*self.full), _old_frechet_distance(*self.full), delta=1e-10)

    def test_hd_full_rank_unchanged(self):
        self.assertAlmostEqual(hellinger_distance(*self.full), _old_hellinger_distance(*self.full), delta=1e-10)

    def test_fc_ignores_roundoff_eigenvalues(self):
        # Rank-deficient covariance whose null-space eigenvalues are +-1e-13 relative "round-off"
        # (the size LAPACK can leave when N < D) and a mean shift that also points into the null space.
        # Inverting those eigenvalues (old default pinv cutoff, ~1e-15 relative) gives a huge
        # quadratic form of either sign, i.e. FC = 0 or inf. Built explicitly so the test does not
        # depend on which LAPACK numpy is linked against.
        rng = np.random.default_rng(0)
        d, rank = 64, 20
        q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        lam = np.concatenate([rng.uniform(1.0, 2.0, rank), 1e-13 * np.where(np.arange(d - rank) % 2, 1.0, -1.0)])
        cov = (q * lam) @ q.T
        diff = q @ np.concatenate([0.1 * np.ones(rank), 0.1 * np.ones(d - rank)])
        mean1, mean2 = np.zeros(d), diff
        fc = frechet_coefficient(mean1, cov, mean2, cov)
        expected = np.exp(-np.sum(0.1**2 / lam[:rank]) / (2 * d))  # mean term on the span only; cov term = 1
        self.assertTrue(np.isfinite(fc))
        # 1e-6: the (unchanged) trace term takes sqrt of round-off eigenvalues of cov @ cov (~1e-8 each)
        self.assertAlmostEqual(fc, expected, delta=1e-6)
        hd = hellinger_distance(mean1, cov, mean2, cov)
        self.assertTrue(np.isfinite(hd))

    def test_fc_identical_distributions(self):
        mean, cov = self.full[:2]
        self.assertAlmostEqual(frechet_coefficient(mean, cov, mean, cov), 1.0, delta=1e-10)


if __name__ == "__main__":
    unittest.main()
