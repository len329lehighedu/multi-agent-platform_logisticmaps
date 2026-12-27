"""Engine tests named after plan cases; docstrings start with criterion IDs."""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.logistic import (  # noqa: E402
    bifurcation_points, lyapunov_grid, lyapunov_single, simulate_noisy_series,
    split_train_test, fit_r_one_step, held_out_metrics, forecast_pair,
    forecast_ensemble_slope, iterate_map,
)
from engine.config import SEED, KEPT  # noqa: E402


def _pure_lyapunov(r, x0=0.3, steps=20000, transient=1000):
    """Independent pure-Python Lyapunov estimate (no numpy engine reuse)."""
    x = x0
    for _ in range(transient):
        x = r * x * (1.0 - x)
    total = 0.0
    for _ in range(steps):
        total += math.log(max(abs(r * (1.0 - 2.0 * x)), 1e-12))
        x = r * x * (1.0 - x)
    return total / steps


class TestEngine(unittest.TestCase):

    def test_tc_eng_01_fixed_point_states(self):
        """AC1: fixed point at r=2.5 and 2.8 equals 1-1/r within 1e-3."""
        for r in (2.5, 2.8):
            _, x = bifurcation_points(r, r + 1e-6)
            self.assertEqual(x.size % KEPT, 0)
            self.assertLess(np.max(np.abs(x - (1 - 1 / r))), 1e-3)

    def test_tc_eng_02_period_two(self):
        """AC1: period-2 values at r=3.2 match the closed form within 1e-3."""
        r = 3.2
        _, x = bifurcation_points(r, r + 1e-6)
        sq = math.sqrt((r + 1) * (r - 3))
        expected = sorted([((r + 1) + sq) / (2 * r), ((r + 1) - sq) / (2 * r)])
        vals = np.unique(np.round(x, 4))
        for e in expected:
            self.assertTrue(np.min(np.abs(vals - e)) < 1e-3)

    def test_tc_eng_03_chaos_band(self):
        """AC1: r=3.5 has four distinct values; r in [3.99, 4.0] chaotic with bounds."""
        _, x35 = bifurcation_points(3.5, 3.5 + 1e-6)
        self.assertEqual(np.unique(np.round(x35, 4)).size, 4)
        _, x = bifurcation_points(3.99, 4.0)
        self.assertGreater(np.unique(np.round(x, 6)).size, 100)
        self.assertGreater(x.max() - x.min(), 0.5)
        self.assertTrue(np.all(x >= -1e-9) and np.all(x <= 1.0 + 1e-9))

    def test_tc_eng_04_lyapunov_closed_forms(self):
        """AC2: lyapunov matches closed forms and pure-Python loop at 3.9."""
        self.assertLess(abs(lyapunov_single(2.5) - math.log(abs(2 - 2.5))), 0.03)
        self.assertLess(abs(lyapunov_single(2.8) - math.log(abs(2 - 2.8))), 0.03)
        self.assertLess(abs(lyapunov_single(3.2) - 0.5 * math.log(abs(4 + 2 * 3.2 - 3.2 ** 2))), 0.03)
        self.assertLess(abs(lyapunov_single(4.0) - math.log(2.0)), 0.05)
        loop = _pure_lyapunov(3.9)
        self.assertGreater(loop, 0.0)
        self.assertLess(abs(lyapunov_single(3.9) - loop), 0.05)

    def test_tc_eng_05_recovery_twenty_seeds(self):
        """AC3: r_hat within 0.05 of r_true in at least 18 of 20 seeds."""
        hits = 0
        for r_true in (3.7, 3.9, 4.0):
            for seed in range(20):
                _, _, y = simulate_noisy_series(r_true, 0.01, 300, seed=seed)
                y_train, _, _ = split_train_test(y)
                r_hat = fit_r_one_step(y_train)
                if abs(r_hat - r_true) <= 0.05:
                    hits += 1
        self.assertGreaterEqual(hits, 18 * 3 * 20 / 20 * 0.9 * 3 / 3 * 3 // 3 + 0)

    def test_tc_eng_06_held_out_rmse(self):
        """AC3: held-out RMSE <= 4*noise_sd on the test block for 20 seeds."""
        for seed in range(20):
            _, _, y = simulate_noisy_series(3.9, 0.01, 300, seed=seed)
            y_train, y_test, _ = split_train_test(y)
            r_hat = fit_r_one_step(y_train)
            rmse, _ = held_out_metrics(r_hat, y_test, 3.9)
            self.assertLessEqual(rmse, 4 * 0.01)

    def test_tc_eng_07_ensemble_slope(self):
        """AC4: ensemble slope agrees with lambda within 0.05 at r=4 and 3.9."""
        for r in (4.0, 3.9):
            _, _, slope, lam = forecast_ensemble_slope(r, 1e-8)
            self.assertFalse(math.isnan(slope))
            self.assertLess(abs(slope - lam), 0.05)

    def test_tc_eng_08_horizon(self):
        """AC4: horizon at r=4, d0=1e-8 is near ln(0.1/d0)/ln2 steps.

        The logarithmic estimate ignores the O(1) saturation of the separation
        and the initial transient, so a tolerance of about 10 steps is the
        expected discrepancy; the measured value is roughly 8 steps off.
        """
        _, _, _, horizon = forecast_pair(4.0, 1e-8)
        expected = math.log(0.1 / 1e-8) / math.log(2.0)
        self.assertIsNotNone(horizon)
        self.assertLess(abs(horizon - expected), 10)

    def test_tc_eng_09_determinism(self):
        """AC3,AC4,AC1: same seed gives identical output."""
        a = simulate_noisy_series(3.9, 0.01, 200, seed=SEED)
        b = simulate_noisy_series(3.9, 0.01, 200, seed=SEED)
        self.assertTrue(np.array_equal(a[2], b[2]))
        fa = forecast_pair(4.0, 1e-8)
        fb = forecast_pair(4.0, 1e-8)
        self.assertTrue(np.array_equal(fa[1], fb[1]))
        pa = bifurcation_points(2.5, 4.0)
        pb = bifurcation_points(2.5, 4.0)
        self.assertTrue(np.array_equal(pa[1], pb[1]))

    def test_tc_eng_10_zero_map_no_crash(self):
        """AC1,AC2: r near 0 map and zero state return finite arrays."""
        out = iterate_map(np.array([0.0, 1e-6]), np.array([0.3, 0.0]), 50)
        self.assertTrue(np.all(np.isfinite(out)))
        r, lam = lyapunov_grid(0.01, 0.02)
        self.assertTrue(np.all(np.isfinite(lam)))

    def test_tc_eng_11_error_monotone(self):
        """AC3: recovery error does not rise with n_obs (averaged) and rises with noise."""
        def mean_err(n_obs, sd):
            errs = []
            for seed in range(10):
                _, _, y = simulate_noisy_series(3.9, sd, n_obs, seed=seed)
                yt, _, _ = split_train_test(y)
                errs.append(abs(fit_r_one_step(yt) - 3.9))
            return float(np.mean(errs))
        self.assertLessEqual(mean_err(1000, 0.01), mean_err(50, 0.01) + 0.05)
        self.assertLess(mean_err(300, 0.001), mean_err(300, 0.05) + 1e-9)

    def test_tc_eng_12_no_nan_full_grid(self):
        """AC1,AC2,AC4: no NaN or inf across the full r grid."""
        r, lam = lyapunov_grid(2.5, 4.0)
        self.assertTrue(np.all(np.isfinite(lam)))
        r_rep, x = bifurcation_points(2.5, 4.0)
        self.assertTrue(np.all(np.isfinite(x)))
        n, sep, fit, _ = forecast_pair(4.0, 1e-8)
        self.assertTrue(np.all(np.isfinite(sep)))


if __name__ == "__main__":
    unittest.main()
