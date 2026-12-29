"""Malformed-input controls and causal missing-value recovery."""
import unittest

import numpy as np
import pandas as pd

from aircast.data import COLUMNS, HORIZONS, prepare


class InputIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dates = pd.date_range("2013-03-01", "2017-02-28 23:00", freq="h")
        hours = np.arange(len(dates))
        cls.frame = pd.DataFrame({c: np.float32(10 + i + np.sin(hours / 24))
                                  for i, c in enumerate(COLUMNS)}, index=dates)

    def test_infinite_readings_equal_explicit_missing(self):
        raw = self.frame.copy()
        # More than six hours of faults: exercise causal fill and training median.
        interval = slice("2014-01-01 00:00", "2014-01-01 10:00")
        raw.loc[interval, "TEMP"] = np.inf
        raw.loc[interval, "PM2.5"] = -np.inf
        raw.loc["2015-08-01 00:00", "PM2.5"] = -1
        expected = raw.replace([np.inf, -np.inf], np.nan)
        expected.loc["2015-08-01 00:00", "PM2.5"] = np.nan
        d, ref = prepare({"site": raw}), prepare({"site": expected})
        np.testing.assert_array_equal(d.x, ref.x)
        np.testing.assert_array_equal(d.target_mean, ref.target_mean)
        self.assertEqual(d.audit["raw_infinite_counts"]["TEMP"], 11)
        self.assertEqual(d.audit["raw_infinite_counts"]["PM2.5"], 11)
        self.assertEqual(d.audit["raw_negative_pollution_counts"]["PM2.5"], 1)
        for name in ("train", "validation", "calibration"):
            s, r = d.samples[name], ref.samples[name]
            np.testing.assert_array_equal(s.origins, r.origins)
            np.testing.assert_array_equal(s.y, r.y)
            np.testing.assert_array_equal(
                s.y, expected["PM2.5"].to_numpy()[s.origins[:, None] + HORIZONS])
        self.assertTrue(np.isfinite(d.x).all())

    def test_hour_gap_equal_explicit_missing(self):
        raw = self.frame.drop(pd.Timestamp("2015-08-01 07:00"))
        expected = self.frame.copy()
        expected.loc["2015-08-01 07:00"] = np.nan
        np.testing.assert_array_equal(prepare({"site": raw}).x, prepare({"site": expected}).x)

    def test_ambiguous_timestamps_rejected(self):
        for bad in (self.frame.set_axis(self.frame.index.tz_localize("UTC")),
                    self.frame.set_axis(self.frame.index + pd.Timedelta(minutes=1)),
                    pd.concat([self.frame, self.frame.iloc[:1]])):
            with self.subTest(index=type(bad.index)):
                with self.assertRaisesRegex(ValueError, "timestamps|DatetimeIndex"):
                    prepare({"site": bad})

    def test_missing_or_ambiguous_column_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing required features"):
            prepare({"site": self.frame.drop(columns="TEMP")})
        with self.assertRaisesRegex(ValueError, "duplicate feature"):
            prepare({"site": pd.concat([self.frame, self.frame[["TEMP"]]], axis=1)})
        bad = self.frame.copy()
        bad["TEMP"] = "broken"
        with self.assertRaisesRegex(ValueError, "real numeric readings"):
            prepare({"site": bad})

    def test_empty_and_all_missing_features_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            prepare({})
        bad = self.frame.copy()
        bad["TEMP"] = np.nan
        with self.assertRaisesRegex(ValueError, "all-missing training feature"):
            prepare({"site": bad})


if __name__ == "__main__":
    unittest.main()
