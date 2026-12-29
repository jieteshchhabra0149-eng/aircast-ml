"""Synthetic coverage of the diagnostic-only preprocessing boundary."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from aircast import calibration_audit, temporal_audit
from aircast.data import BOUNDARIES, COLUMNS, prepare


class DiagnosticIsolationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dates = pd.date_range("2013-03-01", "2017-02-28 23:00", freq="h")
        hours = np.arange(len(dates))
        frame = pd.DataFrame({c: (10 + i + np.sin(hours / 24 + i)).astype(np.float32)
                              for i, c in enumerate(COLUMNS)}, index=dates)
        # Missingness crosses the holdout boundary; the earlier forward-fill
        # and train-only statistics must stay independent of the later values.
        frame.loc["2016-08-31 21:00":"2016-09-01 03:00", "TEMP"] = np.nan
        cls.full_frames = {"a": frame, "b": frame * 2}
        cutoff = pd.Timestamp(BOUNDARIES["test"][0])
        cls.early_frames = {n: f.loc[f.index < cutoff] for n, f in cls.full_frames.items()}
        cls.full = prepare(cls.full_frames)
        cls.early = prepare(cls.early_frames, include_test=False)

    def assert_same_pretest(self, left, right):
        self.assertEqual(left.feature_names, right.feature_names)
        self.assertEqual(left.stations, right.stations)
        self.assertEqual(left.lookback, right.lookback)
        self.assertTrue(left.timestamps.equals(right.timestamps))
        np.testing.assert_array_equal(left.x, right.x)
        np.testing.assert_array_equal(left.pm25, right.pm25)
        np.testing.assert_array_equal(left.target_mean, right.target_mean)
        np.testing.assert_array_equal(left.target_std, right.target_std)
        for name in ("train", "validation", "calibration"):
            for attr in ("stations", "origins", "y"):
                np.testing.assert_array_equal(getattr(left.samples[name], attr),
                                              getattr(right.samples[name], attr))

    def test_pretest_only_needs_no_heldout_rows(self):
        d = self.early
        self.assertEqual(list(d.samples), ["train", "validation", "calibration"])
        self.assertEqual(list(d.audit["split_boundaries"]), list(d.samples))
        self.assertEqual(d.timestamps[-1], pd.Timestamp("2016-08-31 23:00"))
        self.assertEqual(d.x.shape[1], len(d.timestamps))
        self.assertEqual(d.audit["raw_rows"], len(d.timestamps) * len(d.stations))
        self.assertTrue(all(len(s) > 0 for s in d.samples.values()))

    def test_full_benchmark_behaviour_and_exact_historical_parity(self):
        full, early = self.full, self.early
        self.assertIn("test", full.samples)
        self.assertLess(full.timestamps[0], early.timestamps[-1])
        self.assertGreater(full.timestamps[-1], early.timestamps[-1])
        # Only compare the earlier features of this synthetic full-period input.
        full_prefix = prepare(self.full_frames, include_test=False)
        self.assert_same_pretest(early, full_prefix)
        np.testing.assert_array_equal(early.x, full.x[:, :len(early.timestamps)])
        np.testing.assert_array_equal(early.pm25, full.pm25[:, :len(early.timestamps)])
        np.testing.assert_array_equal(early.target_mean, full.target_mean)
        np.testing.assert_array_equal(early.target_std, full.target_std)
        for name in early.samples:
            for attr in ("stations", "origins", "y"):
                np.testing.assert_array_equal(getattr(early.samples[name], attr),
                                              getattr(full.samples[name], attr))

    def test_final_period_values_do_not_enter_features_or_counts(self):
        mutated = {n: f.copy() for n, f in self.full_frames.items()}
        for frame in mutated.values():
            frame.loc["2016-09-01":, :] = np.inf
            frame.loc["2016-09-01":, "PM2.5"] = -999.0
        actual = prepare(mutated, include_test=False)
        self.assert_same_pretest(self.early, actual)
        self.assertEqual(actual.audit, self.early.audit)

    def test_required_splits_fail_with_actionable_error(self):
        with self.assertRaisesRegex(ValueError, "^no observed targets in test split"):
            prepare(self.early_frames)  # Full benchmark still requires final test.
        # Pre-test mode is not a way to bypass missing training/calibration targets.
        truncated = {n: f.loc[f.index < pd.Timestamp("2016-01-01")]
                     for n, f in self.early_frames.items()}
        with self.assertRaisesRegex(ValueError, "^no observed targets in calibration split"):
            prepare(truncated, include_test=False)

    def test_both_audit_entrypoints_choose_pretest_mode(self):
        # Synthetic bytes, mocked parser, actual prepare path. Stop before model
        # fitting because this test is about the data boundary, not performance.
        class Prepared(Exception):
            pass

        def check_prepare(frames, **kwargs):
            self.assertEqual(kwargs, {"stride": 6, "include_test": False})
            d = prepare(frames, **kwargs)
            self.assert_same_pretest(self.early, d)
            self.assertNotIn("test", d.samples)
            raise Prepared

        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / "synthetic.zip"
            blob = b"synthetic-test-fixture"
            archive.write_bytes(blob)
            for module in (calibration_audit, temporal_audit):
                with self.subTest(module=module.__name__):
                    with patch.object(module, "DATA_SHA256", hashlib.sha256(blob).hexdigest()), \
                         patch.object(module, "read_stations", return_value=self.early_frames), \
                         patch.object(module, "prepare", side_effect=check_prepare) as spy:
                        with self.assertRaises(Prepared):
                            module.run(archive)
                        spy.assert_called_once()


if __name__ == "__main__":
    unittest.main()
