import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd

from aircast.data import Samples
from aircast.temporal_audit import baseline_predictions, block_bootstrap_delta, diagnostic_splits, summarize


class TemporalAuditTests(unittest.TestCase):
    def test_constant_paired_difference(self):
        r = block_bootstrap_delta([0,0,24,24,48,48], [2,4,6,8,10,12],
                                  [1,3,5,7,9,11], block_days=2, reps=100)
        self.assertEqual(r["ci_95_percentile"], [-1., -1.])

    def test_order_invariance_and_seed(self):
        orig = np.repeat(np.arange(8)*24, 3)
        a = np.arange(len(orig))
        b = a+np.repeat(np.arange(8), 3)
        one = block_bootstrap_delta(orig, a, b, block_days=3, reps=100, seed=5)
        ix = np.arange(len(orig))[::-1]
        two = block_bootstrap_delta(orig[ix], a[ix], b[ix], block_days=3, reps=100, seed=5)
        self.assertEqual(one, two)
        self.assertEqual(one["delta_mae"], 3.5)

    def test_calendar_day_gaps(self):
        r = block_bootstrap_delta([0,48,72], [1,2,4], [1,2,4], block_days=2, reps=100)
        self.assertEqual(r["calendar_days"], 4)
        self.assertEqual(r["ci_95_percentile"], [0., 0.])

    def test_short_block_rejected(self):
        with self.assertRaises(ValueError):
            block_bootstrap_delta([0,1], [1,2], [2,3], 2, 100)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            block_bootstrap_delta([0,24], [1,np.nan], [1,2], 1, 100)
        with self.assertRaises(ValueError):
            block_bootstrap_delta([0,24], [1,-2], [1,2], 1, 100)
        with self.assertRaises(ValueError):
            block_bootstrap_delta([0.,24.], [1,2], [1,2], 1, 100)

    def test_seasonal_equals_persistence_at_24h(self):
        d = SimpleNamespace(pm25=np.stack([np.arange(100), np.arange(100)+100]))
        s = Samples(np.array([0,1]), np.array([48,72]), np.zeros((2,2)))
        p = baseline_predictions(d, s)
        np.testing.assert_array_equal(p["persistence"], [[48,48],[172,172]])
        np.testing.assert_array_equal(p["seasonal_24h"], [[30,48],[154,172]])

    def test_group_summary_counts_and_labels(self):
        d = SimpleNamespace(timestamps=pd.date_range("2016-05-31", periods=49, freq="h"),
                            stations=["site_a","site_b"])
        s = Samples(np.array([0,1]), np.array([0,24]), np.array([[150,20],[5,160]]))
        pred = {"model": np.array([[100,10],[5,100]])}
        r = summarize("audit", s, pred, d)
        lookup = {(x["horizon_hours"],x["group"],x["name"]):x for x in r}
        self.assertEqual(lookup[(6,"pm25","severe_ge150")]["mae"], 50.)
        self.assertEqual(lookup[(24,"pm25","severe_ge150")]["mae"], 60.)
        self.assertEqual(lookup[(6,"all","all")]["n"], 2)
        self.assertEqual(lookup[(6,"origin_month","2016-05")]["mae"], 50.)

    def test_split_selection_does_not_access_test(self):
        ts = pd.date_range("2016-04-28", "2016-09-03", freq="h")
        val = Samples(np.array([0]), np.array([0]), np.ones((1,2)))
        cal = Samples(np.array([0,0]), np.array([24,96]), np.ones((2,2)))
        # No test key exists deliberately.
        d = SimpleNamespace(timestamps=ts, samples={"validation":val,"calibration":cal})
        parts = diagnostic_splits(d)
        self.assertEqual(list(parts), ["validation_2015","audit_2016"])
        np.testing.assert_array_equal(parts["audit_2016"].origins, [96])


if __name__ == "__main__":
    unittest.main()
