"""AI-assisted temporal/station error audit; original final test is not evaluated."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .calibration_audit import tabular_features
from .output import require_new_path, write_new_report
from .data import DATA_URL, DATA_SHA256, HORIZONS, Samples, prepare, read_stations

SEVERE_PM25 = 150
AUDIT_CUT = "2016-05-01"
DIAGNOSTIC_END = "2016-09-01"


def block_bootstrap_delta(origins, ref_abs_error, candidate_abs_error,
                          block_days=7, reps=1000, seed=42):
    """Paired sample-weighted MAE delta, resampling contiguous days across all sites.

    Calendar positions include missing days; each sampled day preserves the
    counts/errors of all observations at that day's forecast origins. This is
    a descriptive percentile interval, not a guarantee under distribution shift.
    """
    o = np.asarray(origins)
    r = np.asarray(ref_abs_error, dtype=float)
    c = np.asarray(candidate_abs_error, dtype=float)
    if not (o.ndim == r.ndim == c.ndim == 1 and len(o) == len(r) == len(c) and len(r)):
        raise ValueError("aligned nonempty origin/error vectors required")
    if not np.issubdtype(o.dtype, np.integer):
        raise ValueError("origins must be integer hourly positions")
    if not (np.isfinite(r).all() and np.isfinite(c).all()) or (r < 0).any() or (c < 0).any():
        raise ValueError("errors must be finite and nonnegative")
    if not (isinstance(block_days, int) and isinstance(reps, int) and block_days >= 1 and reps >= 1):
        raise ValueError("positive integer block size and replicates required")
    days = np.floor_divide(o, 24)
    idx = days - days.min()
    ndays = int(idx.max()) + 1
    if ndays < block_days:
        raise ValueError("not enough days for a block")
    daily_sums = np.bincount(idx, weights=c-r, minlength=ndays)
    daily_n = np.bincount(idx, minlength=ndays)
    rng = np.random.default_rng(seed)
    nblocks = int(np.ceil(ndays/block_days))
    starts = rng.integers(0, ndays-block_days+1, size=(reps, nblocks))
    picked = (starts[:, :, None] + np.arange(block_days)).reshape(reps, -1)[:, :ndays]
    denom = daily_n[picked].sum(1)
    usable = denom > 0
    if not usable.any():
        raise ValueError("no usable bootstrap resamples")
    delta = daily_sums[picked].sum(1)[usable] / denom[usable]
    return {
        "delta_mae": float((c-r).mean()),
        "ci_95_percentile": [float(x) for x in np.quantile(delta, [.025, .975])],
        "calendar_days": ndays, "reps_used": int(usable.sum()),
        "block_days": block_days, "seed": seed,
    }


def diagnostic_splits(dataset):
    """Choose fixed earlier diagnostic ranges; never access the original test samples."""
    cal = dataset.samples["calibration"]
    ca = cal.origins >= dataset.timestamps.searchsorted(AUDIT_CUT)
    audit = Samples(cal.stations[ca], cal.origins[ca], cal.y[ca])
    splits = {"validation_2015": dataset.samples["validation"], "audit_2016": audit}
    end = pd.Timestamp(DIAGNOSTIC_END)
    for samples in splits.values():
        if len(samples) == 0 or not (dataset.timestamps[samples.origins+max(HORIZONS)] < end).all():
            raise ValueError("diagnostic origins must precede final test and have in-period targets")
    return splits


def baseline_predictions(dataset, samples):
    """Forecast using last value and the corresponding hour one day earlier.

    At the 24-hour horizon these are the same prediction, not two independent models.
    """
    return {
        "persistence": np.repeat(dataset.pm25[samples.stations, samples.origins, None],
                                 len(HORIZONS), axis=1),
        "seasonal_24h": dataset.pm25[samples.stations[:, None],
                                   samples.origins[:, None]+np.asarray(HORIZONS)-24],
    }


def summarize(split, samples, predictions, dataset):
    """MAE by split/horizon, station, forecast-origin month, and observed severity."""
    rows = []
    n = len(samples)
    for j, h in enumerate(HORIZONS):
        actual = samples.y[:, j]
        errors = {k: np.abs(actual-p[:, j]) for k, p in predictions.items()}
        severe = actual >= SEVERE_PM25
        months = dataset.timestamps[samples.origins].strftime("%Y-%m").to_numpy()
        groups = [
            ("all", "all", np.ones(n, dtype=bool)),
            ("pm25", "severe_ge150", severe),
            ("pm25", "below150", ~severe),
        ]
        groups += [("station", site, samples.stations == k)
                   for k, site in enumerate(dataset.stations)]
        groups += [("origin_month", m, months == m) for m in np.unique(months)]
        for group, name, mask in groups:
            if not mask.any():
                continue
            for model, err in errors.items():
                rows.append({"split": split, "horizon_hours": h, "group": group,
                             "name": name, "model": model, "n": int(mask.sum()),
                             "mae": float(err[mask].mean())})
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
    splits = diagnostic_splits(d)
    with threadpool_limits(limits=2):
        train = d.samples["train"]
        xtrain = tabular_features(d, train)
        targets = d.transform_target(train.y)
        trees = [HistGradientBoostingRegressor(
                    max_iter=100, learning_rate=.08, max_leaf_nodes=31,
                    min_samples_leaf=30, l2_regularization=1., early_stopping=False,
                    random_state=42).fit(xtrain, targets[:, i])
                 for i in range(len(HORIZONS))]
        predictions = {}
        for split, samples in splits.items():
            x = tabular_features(d, samples)
            predictions[split] = baseline_predictions(d, samples)
            predictions[split]["hist_gradient_boosting"] = d.inverse_target(
                np.column_stack([m.predict(x) for m in trees]))
    rows, bootstrap = [], []
    for split, samples in splits.items():
        pred = predictions[split]
        rows.extend(summarize(split, samples, pred, d))
        for j, h in enumerate(HORIZONS):
            ref = np.abs(samples.y[:, j]-pred["persistence"][:, j])
            for candidate in ("seasonal_24h", "hist_gradient_boosting"):
                cand = np.abs(samples.y[:, j]-pred[candidate][:, j])
                bootstrap.append({
                    "split": split, "horizon_hours": h, "candidate": candidate,
                    "reference": "persistence",
                    **block_bootstrap_delta(samples.origins, ref, cand),
                })
    return {
        "data_sha256": DATA_SHA256,
        "scope": "diagnostic only; original held-out final test not evaluated",
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "split_counts": {k: len(s) for k, s in splits.items()},
        "split_origin_ranges": {k: [str(d.timestamps[s.origins.min()]),
                                     str(d.timestamps[s.origins.max()])]
                                for k, s in splits.items()},
        "model_training": "original training period only",
        "stride_hours": 6, "block_days": 7, "bootstrap_replicates": 1000,
        "bootstrap_seed": 42, "severe_observed_pm25_threshold": SEVERE_PM25,
        "bootstrap": bootstrap, "group_metrics": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.out is not None:
        require_new_path(args.out)
    payload = json.dumps(run(args.archive), indent=2, allow_nan=False) + "\n"
    if args.out:
        write_new_report(args.out, payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
