"""AC5: invalid inputs raise ValueError with a message and never crash."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.check_inputs import (  # noqa: E402
    check_r_range, check_r, check_noise_sd, check_d0, check_n_obs,
)


class TestInputs(unittest.TestCase):

    def test_tc_inp_01_r_validation(self):
        """AC5: r_min >= r_max, r outside (0,4], non-numeric r rejected."""
        with self.assertRaises(ValueError) as cm:
            check_r_range(3.0, 2.0)
        self.assertIn("smaller", str(cm.exception))
        with self.assertRaises(ValueError):
            check_r(5.0)
        with self.assertRaises(ValueError):
            check_r("abc")

    def test_tc_inp_02_noise_and_d0(self):
        """AC5: noise_sd and d0 bounds rejected with messages."""
        for bad in (0.0, -0.1, float("nan"), float("inf"), 0.5):
            with self.assertRaises(ValueError):
                check_noise_sd(bad)
        for bad in (0.0, -1e-8, 1e-13, 0.1):
            with self.assertRaises(ValueError):
                check_d0(bad)

    def test_tc_inp_03_n_obs_and_nan(self):
        """AC5: n_obs out of range, non-integer, NaN and inf rejected."""
        for bad in (10, 2000, 3.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                check_n_obs(bad)
        with self.assertRaises(ValueError):
            check_r(float("nan"))


if __name__ == "__main__":
    unittest.main()
