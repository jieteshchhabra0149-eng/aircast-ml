"""AI-assisted calibration-period audit of causal rolling predictive intervals."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .output import require_new_path, write_new_report
from .data import DATA_URL, DATA_SHA256, HORIZONS, prepare, read_stations


def quantile(errors, coverage=.9):
    """Finite-sample conformal rank (no independence guarantee for time series)."""
    a = np.asarray(errors, dtype=np.float64)
    if a.ndim != 1 or len(a) == 0 or not np.isfinite(a).all():
        raise ValueError("finite nonempty one-dimensional errors required")
    if not 0 < coverage < 1:
        raise ValueError("coverage must be in (0, 1)")
    rank = min(len(a), int(np.ceil((len(a) + 1) * coverage))) - 1
    return float(np.partition(a, rank)[rank])


def historical_widths(origins, errors, query_origins, horizon_hours,
                      fallback, days=28, min_count=100):
    """Rolling residuals with realized label time <= query origin (integer hours)."""
    origins = np.asarray(origins, dtype=np.int64)
    errors = np.asarray(errors, dtype=np.float64)
    query_origins = np.asarray(query_origins, dtype=np.int64)
    if (origins.shape != errors.shape or origins.ndim != 1 or
            not np.isfinite(errors).all() or (errors < 0).any()):
        raise ValueError("invalid origin/error vectors")
    if (query_origins.ndim != 1 or horizon_hours < 1 or days < 1 or
            min_count < 1 or not np.isfinite(fallback) or fallback < 0):
        raise ValueError("invalid calibration configuration")
    order = np.argsort(origins, kind="stable")
    realized = origins[order] + horizon_hours
    ordered = errors[order]
    unique, inverse = np.unique(query_origins, return_inverse=True)
    widths = np.empty(len(unique), dtype=float)
    counts = np.empty(len(unique), dtype=int)
    for i, t in enumerate(unique):
        a = np.searchsorted(realized, t - days * 24, side="left")
        b = np.searchsorted(realized, t, side="right")
        counts[i] = b - a
        widths[i] = quantile(ordered[a:b]) if counts[i] >= min_count else fallback
    return widths[inverse], counts[inverse]


def tabular_features(dataset, samples):
    """Match the benchmark's past-only tabular feature construction."""
    pieces = []
    for start in range(0, len(samples), 2048):
        ix = np.arange(start, min(start + 2048, len(samples)))
        win = dataset.windows(samples, ix)
        blocks = [win[:, -1-lag, :] for lag in (0, 1, 3, 6, 12, 24, 47)]
        for size in (6, 24, 48):
            blocks.append(win[:, -size:, :22].mean(axis=1))
            blocks.append(win[:, -size:, :22].std(axis=1))
        assert all(b.ndim == 2 and len(b) == len(ix) for b in blocks)
        pieces.append(np.concatenate(blocks, axis=1))
    return np.concatenate(pieces).astype(np.float32)


def audit_model(name, pred, s, fit, audit):
    rows = []
    for j, h in enumerate(HORIZONS):
        err = np.abs(s.y[:, j] - pred[:, j])
        static = quantile(err[fit])
        widths, counts = historical_widths(s.origins, err, s.origins[audit],
                                           h, static)
        y, p = s.y[audit, j], pred[audit, j]
        groups, high = s.stations[audit], y >= 150
        for method, w in (("fixed", np.full(len(y), static)),
                          ("rolling_28d", widths)):
            lo, hi = np.maximum(p - w, 0), p + w
            covered = (y >= lo) & (y <= hi)
            rows.append({
                "model": name, "horizon_hours": h, "method": method,
                "coverage": float(covered.mean()),
                "mean_interval_width": float((hi - lo).mean()),
                "mae": float(np.abs(p - y).mean()),
                "high_pm25_count": int(high.sum()),
                "high_pm25_coverage": float(covered[high].mean()) if high.any() else None,
                "worst_station_coverage": min(float(covered[groups == k].mean())
                                              for k in np.unique(groups)),
                "calibration_half_width": static if method == "fixed" else None,
                "mean_rolling_half_width": float(w.mean()) if method != "fixed" else None,
                "min_rolling_count": int(counts.min()) if method != "fixed" else None,
            })
    return rows


def run(archive=None):
    if archive:
        blob = Path(archive).read_bytes()
    else:
        with urlopen(DATA_URL, timeout=90) as response:
            blob = response.read()
    if hashlib.sha256(blob).hexdigest() != DATA_SHA256:
        raise ValueError("UCI archive hash mismatch")
    d = prepare(read_stations(io.BytesIO(blob)), stride=6, include_test=False)
    s = d.samples["calibration"]
    cut = d.timestamps.searchsorted("2016-05-01")
    fit = s.origins + max(HORIZONS) < cut
    audit = s.origins >= cut
    assert not (fit & audit).any()
    assert (d.timestamps[s.origins[fit]] >= pd.Timestamp("2016-01-01")).all()
    assert (d.timestamps[s.origins[audit] + max(HORIZONS)] <
            pd.Timestamp("2016-09-01")).all()
    pred = np.repeat(d.pm25[s.stations, s.origins, None], len(HORIZONS), axis=1)
    rows = audit_model("persistence", pred, s, fit, audit)
    with threadpool_limits(limits=2):
        xtrain = tabular_features(d, d.samples["train"])
        xcal = tabular_features(d, s)
        ty = d.transform_target(d.samples["train"].y)
        trees = [
            HistGradientBoostingRegressor(
                max_iter=100, learning_rate=.08, max_leaf_nodes=31,
                min_samples_leaf=30, l2_regularization=1., early_stopping=False,
                random_state=42).fit(xtrain, ty[:, i])
            for i in range(len(HORIZONS))
        ]
        pred = d.inverse_target(np.column_stack([tree.predict(xcal) for tree in trees]))
    rows.extend(audit_model("hist_gradient_boosting", pred, s, fit, audit))
    return {
        "data_sha256": DATA_SHA256, "nominal_coverage": .9, "rolling_days": 28,
        "minimum_residuals": 100, "fixed_calibration_end_exclusive": "2016-05-01",
        "audit_end_exclusive": "2016-09-01",
        "split": {"fit": int(fit.sum()), "audit": int(audit.sum()),
                  "boundary_excluded": int((~fit & ~audit).sum())},
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description="Calibration-only temporal robustness audit; original test untouched.")
    parser.add_argument("--archive", type=Path, default=None,
                        help="Local verified UCI archive; default fetch official archive into memory.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()
    if args.out is not None:
        require_new_path(args.out)
    result = run(args.archive)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        write_new_report(args.out, payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
