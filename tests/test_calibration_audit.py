import numpy as np
from aircast.calibration_audit import quantile, historical_widths


def test_split_quantile_rank():
    assert quantile([1, 2, 3, 4, 5], .6) == 4 and quantile([3], .9) == 3


def test_only_realized_labels():
    w, c = historical_widths([0, 6, 12, 18], [1, 2, 3, 1000], [12, 18], 6, 10, 1, 1)
    assert np.all(w == [2, 3]) and np.all(c == [2, 3])


def test_no_future_label_leakage():
    w1, c1 = historical_widths([0, 6, 12, 18], [1, 2, 3, 1000], [12], 6, 10, 1, 1)
    w2, c2 = historical_widths([0, 6, 12, 18], [1, 2, 999, 999], [12], 6, 10, 1, 1)
    assert np.array_equal(w1, w2) and np.array_equal(c1, c2)


def test_fallback_and_window_boundary():
    w, c = historical_widths([0, 6], [1, 2], [0, 6, 24, 30], 6, 10, 1, 2)
    assert np.all(w == [10, 10, 2, 2]) and np.all(c == [0, 1, 2, 2])


def test_duplicate_origins_same_width():
    w, c = historical_widths([0, 0, 6], [3, 2, 9], [6, 6], 6, 10, 1, 1)
    assert np.all(w == [3, 3]) and np.all(c == [2, 2])
