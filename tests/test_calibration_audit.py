"""Protect causal interval calibration using the standard CI test runner."""
import unittest

import numpy as np
from aircast.calibration_audit import quantile, historical_widths


class CalibrationAuditTests(unittest.TestCase):
    def test_split_quantile_rank(self):
        self.assertEqual(quantile([1, 2, 3, 4, 5], .6), 4)
        self.assertEqual(quantile([3], .9), 3)

    def test_only_realized_labels(self):
        w, c = historical_widths([0, 6, 12, 18], [1, 2, 3, 1000],
                                 [12, 18], 6, 10, 1, 1)
        np.testing.assert_array_equal(w, [2, 3])
        np.testing.assert_array_equal(c, [2, 3])

    def test_no_future_label_leakage(self):
        w1, c1 = historical_widths([0, 6, 12, 18], [1, 2, 3, 1000],
                                   [12], 6, 10, 1, 1)
        w2, c2 = historical_widths([0, 6, 12, 18], [1, 2, 999, 999],
                                   [12], 6, 10, 1, 1)
        np.testing.assert_array_equal(w1, w2)
        np.testing.assert_array_equal(c1, c2)

    def test_fallback_and_window_boundary(self):
        w, c = historical_widths([0, 6], [1, 2], [0, 6, 24, 30],
                                 6, 10, 1, 2)
        np.testing.assert_array_equal(w, [10, 10, 2, 2])
        np.testing.assert_array_equal(c, [0, 1, 2, 2])

    def test_duplicate_origins_same_width(self):
        w, c = historical_widths([0, 0, 6], [3, 2, 9], [6, 6],
                                 6, 10, 1, 1)
        np.testing.assert_array_equal(w, [3, 3])
        np.testing.assert_array_equal(c, [2, 2])


if __name__ == "__main__":
    unittest.main()
