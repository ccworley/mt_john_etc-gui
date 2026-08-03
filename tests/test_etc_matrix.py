import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from mj_etc import ETC


class TestETCMatrixCoverage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.package_dir = root / "mj_etc"
        cls.bandpass_table = pd.read_csv(cls.package_dir / "bandpass_params.csv")
        cls.camera_table = pd.read_csv(cls.package_dir / "camera_params.csv")
        cls.telescope_table = pd.read_csv(cls.package_dir / "telescope_params.csv")

    def test_supported_detector_filter_telescope_combinations(self):
        telescopes = list(self.telescope_table["name"].values)

        tested = 0
        for detector in self.camera_table["name"].values:
            qe_col = detector + "_qe"
            self.assertIn(qe_col, self.bandpass_table.columns)

            supported_rows = self.bandpass_table[self.bandpass_table[qe_col] > 0]
            for _, row in supported_rows.iterrows():
                band = row["name"]
                for telescope in telescopes:
                    etc = ETC(band, detector, telescope, moon_phase="dark")
                    snr = etc.snr_for_time(30, mag=20)
                    self.assertTrue(np.isfinite(float(snr.value)))
                    tested += 1

        self.assertGreater(tested, 0)

    def test_unsupported_detector_filter_combination_raises(self):
        telescope = self.telescope_table.iloc[0]["name"]

        found_unsupported = False
        for detector in self.camera_table["name"].values:
            qe_col = detector + "_qe"
            unsupported = self.bandpass_table[self.bandpass_table[qe_col] == 0]
            if len(unsupported) == 0:
                continue

            band = unsupported.iloc[0]["name"]
            with self.assertRaises(ValueError):
                ETC(band, detector, telescope, moon_phase="dark")
            found_unsupported = True
            break

        self.assertTrue(found_unsupported)


if __name__ == "__main__":
    unittest.main()
