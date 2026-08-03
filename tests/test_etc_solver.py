import unittest

import numpy as np
import astropy.units as u

from mj_etc import ETC


class TestETCSolver(unittest.TestCase):
    def setUp(self):
        self.etc = ETC("moaR", "MOA", "1.8m", moon_phase="dark")

    def test_bright_target_boundary_classification(self):
        # Very bright MOA targets can hit target SNR below the minimum mechanical exposure.
        solve_time = self.etc.time_for_snr(5, mag=8, time_start=0.1, time_stop=200, time_step=1.0)
        self.assertIsNotNone(solve_time)
        self.assertTrue(hasattr(solve_time, "unit"))
        self.assertEqual(self.etc.last_time_solve["status"], "below_min_exposure_limit")
        self.assertAlmostEqual(solve_time.to_value(u.s), 5.0, places=6)

    def test_faint_target_no_solution_classification(self):
        solve_time = self.etc.time_for_snr(200, mag=28, time_start=0.1, time_stop=200, time_step=1.0)
        self.assertIsNone(solve_time)
        self.assertEqual(self.etc.last_time_solve["status"], "above_max_time_grid")

    def test_time_for_snr_round_trip_consistency(self):
        target = 100
        solve_time = self.etc.time_for_snr(target, mag=20, time_start=0.1, time_stop=5000, time_step=1.0)
        self.assertIsNotNone(solve_time)
        self.assertIn(self.etc.last_time_solve["status"], {"solved_interpolated", "below_min_time_grid"})

        recovered = self.etc.snr_for_time(solve_time, mag=20)
        self.assertTrue(np.isfinite(recovered.value))
        # Interpolation plus model granularity should still keep recovery close.
        self.assertLess(abs(recovered.value - target), 1.5)

    def test_snr_for_time_coerces_scalar_seconds(self):
        snr = self.etc.snr_for_time(10, mag=22)
        self.assertTrue(hasattr(snr, "value"))
        self.assertTrue(np.isfinite(snr.value))

    def test_snr_for_time_clamps_below_moa_minimum(self):
        snr_below_floor = self.etc.snr_for_time(1, mag=22)
        snr_at_floor = self.etc.snr_for_time(5, mag=22)
        self.assertAlmostEqual(float(snr_below_floor.value), float(snr_at_floor.value), places=6)
        self.assertEqual(self.etc.last_exposure_adjustment["min_exposure_s"], 5.0)
        self.assertTrue(self.etc.last_exposure_adjustment["in_warning_region"])


if __name__ == "__main__":
    unittest.main()
