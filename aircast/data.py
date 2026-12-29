"""Load the official UCI dataset; prepare chronological, causal forecast samples."""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen
import zipfile

import numpy as np
import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/static/public/501/beijing%2Bmulti%2Bsite%2Bair%2Bquality%2Bdata.zip"
DATA_SHA256 = "b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4"
COLUMNS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
HORIZONS = (6, 24)
LOOKBACK = 48
BOUNDARIES = {
    "train": ("2013-03-01", "2015-07-01"),
    "validation": ("2015-07-01", "2016-01-01"),
    "calibration": ("2016-01-01", "2016-09-01"),
    "test": ("2016-09-01", "2017-03-01"),
}


def get_archive(path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urlopen(DATA_URL, timeout=120) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != DATA_SHA256:
            raise ValueError("UCI archive hash mismatch; inspect source before accepting changed data.")
        path.write_bytes(payload)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError("UCI archive hash mismatch.")
    return path


def read_stations(archive: Path) -> dict[str, pd.DataFrame]:
    with zipfile.ZipFile(archive) as outer:
        nested_name = next(n for n in outer.namelist() if n.endswith("20170228.zip"))
        with zipfile.ZipFile(io.BytesIO(outer.read(nested_name))) as nested:
            data = {}
            for name in sorted(nested.namelist()):
                if not Path(name).name.startswith("PRSA_Data_") or not name.endswith(".csv"):
                    continue
                raw = pd.read_csv(io.BytesIO(nested.read(name)), na_values=["NA"])
                station = str(raw.station.iloc[0])
                if not raw.station.eq(station).all():
                    raise ValueError(f"mixed station values in {name}")
                dates = pd.to_datetime(raw[["year","month","day","hour"]])
                frame = raw[COLUMNS].copy()
                frame.index = pd.DatetimeIndex(dates)
                if frame.index.has_duplicates:
                    raise ValueError(f"duplicate timestamps in {station}")
                data[station] = frame.sort_index()
    if len(data) != 12 or sum(map(len, data.values())) != 420768:
        raise ValueError("Unexpected number of stations/observations.")
    return data


@dataclass
class Samples:
    stations: np.ndarray
    origins: np.ndarray
    y: np.ndarray

    def __len__(self) -> int:
        return len(self.origins)


@dataclass
class Dataset:
    x: np.ndarray
    pm25: np.ndarray
    timestamps: pd.DatetimeIndex
    stations: list[str]
    feature_names: list[str]
    samples: dict[str, Samples]
    target_mean: np.ndarray
    target_std: np.ndarray
    audit: dict
    lookback: int = LOOKBACK

    def windows(self, s: Samples, indices: np.ndarray) -> np.ndarray:
        offsets = np.arange(-self.lookback + 1, 1)
        return self.x[s.stations[indices, None], s.origins[indices, None] + offsets]

    def transform_target(self, y: np.ndarray) -> np.ndarray:
        return ((np.log1p(y) - self.target_mean) / self.target_std).astype(np.float32)

    def inverse_target(self, y: np.ndarray) -> np.ndarray:
        return np.maximum(np.expm1(np.clip(y * self.target_std + self.target_mean, 0, 10)), 0)


def prepare(frames: dict[str,pd.DataFrame], stride: int = 6, lookback: int = LOOKBACK,
            *, include_test: bool = True) -> Dataset:
    """Fit fallback medians, scale features and normalize targets on training only.
    Forward-fill *past* measurements at most 6 hours; never backfill/center.
    Labels must be observed at both horizons and stay in the same time split.
    For pre-test diagnostics, include_test=False excludes the final period
    before feature/label construction and does not require final test rows.
    The benchmark retains the full chronological split by default.
    """
    if stride < 1 or lookback < 48:
        raise ValueError("stride must be positive and lookback >= 48")
    if not frames:
        raise ValueError("at least one station is required")
    for name, frame in frames.items():
        if not isinstance(name, str) or not name:
            raise ValueError("station names must be nonempty strings")
        if not isinstance(frame, pd.DataFrame):
            raise ValueError(f"{name}: expected a DataFrame")
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is not None:
            raise ValueError(f"{name}: expected timezone-naive hourly DatetimeIndex")
        if frame.index.hasnans or frame.index.has_duplicates:
            raise ValueError(f"{name}: timestamps must be unique and nonmissing")
        if not (frame.index == frame.index.floor("h")).all():
            raise ValueError(f"{name}: timestamps must align to whole hours")
        if not frame.columns.is_unique:
            raise ValueError(f"{name}: duplicate feature columns")
        missing = set(COLUMNS).difference(frame.columns)
        if missing:
            raise ValueError(f"{name}: missing required features {sorted(missing)}")
        if not all(pd.api.types.is_numeric_dtype(frame[c]) and
                   not pd.api.types.is_complex_dtype(frame[c]) and
                   not pd.api.types.is_bool_dtype(frame[c]) for c in COLUMNS):
            raise ValueError(f"{name}: required features must be real numeric readings")
    names = sorted(frames)
    boundaries = {name: bounds for name, bounds in BOUNDARIES.items()
                  if include_test or name != "test"}
    first = pd.Timestamp(BOUNDARIES["train"][0])
    last = pd.Timestamp(list(boundaries.values())[-1][1]) - pd.Timedelta(hours=1)
    dates = pd.date_range(first, last, freq="h")
    raw = np.stack([frames[n].reindex(dates)[COLUMNS].to_numpy(dtype=np.float32) for n in names])
    # Treat both infinities as missing; never propagate them to training statistics.
    infinite = np.isinf(raw)
    raw[infinite] = np.nan
    # Pollution concentrations cannot be negative; do not fabricate labels.
    negative = raw[:,:,:6] < 0
    raw[:,:,:6] = np.where(negative, np.nan, raw[:,:,:6])
    target = raw[:,:,0].copy()
    train_rows = dates < pd.Timestamp(BOUNDARIES["train"][1])
    training = raw[:,train_rows,:]
    if np.isnan(training).all(axis=(0,1)).any():
        raise ValueError("all-missing training feature")
    median = np.nanmedian(training, axis=(0,1))
    filled = np.stack([pd.DataFrame(r).ffill(limit=6).fillna(dict(enumerate(median))).to_numpy(dtype=np.float32)
                       for r in raw])
    mean = filled[:,train_rows,:].mean(axis=(0,1))
    std = np.maximum(filled[:,train_rows,:].std(axis=(0,1)), 1e-5)
    normalized = (filled - mean) / std
    hour = dates.hour.to_numpy()
    day = dates.dayofyear.to_numpy()
    calendar = np.stack([np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24),
                         np.sin(2*np.pi*day/365.25), np.cos(2*np.pi*day/365.25)], axis=-1)
    cal = np.broadcast_to(calendar[None,:,:],(len(names),len(dates),4))
    site = np.broadcast_to(np.eye(len(names),dtype=np.float32)[:,None,:], (len(names),len(dates),len(names)))
    x = np.concatenate([normalized, np.isnan(raw).astype(np.float32), cal, site],axis=-1).astype(np.float32)
    samples = {}
    for key,(start,end) in boundaries.items():
        lo = max(int(dates.searchsorted(start)),lookback-1)
        hi = int(dates.searchsorted(end)) - max(HORIZONS)
        # fixed-stride common sample pool, all models use exactly same origin
        origins = np.arange(lo,hi,stride,dtype=np.int64)
        sites = np.repeat(np.arange(len(names),dtype=np.int64),len(origins))
        ticks = np.tile(origins,len(names))
        y = target[sites[:,None],ticks[:,None]+np.asarray(HORIZONS)]
        ok = np.isfinite(y).all(axis=1)
        samples[key] = Samples(sites[ok],ticks[ok],y[ok].astype(np.float32))
        if not len(samples[key]):
            raise ValueError(f"no observed targets in {key} split; "
                             "need both forecast horizons within the split")
    train_y = np.log1p(samples["train"].y)
    audit = {
        "raw_rows": int(np.prod(raw.shape[:2])), "sites": names,
        "start": str(dates[0]), "end": str(dates[-1]),
        "feature_count": x.shape[-1], "lookback_hours": lookback,
        "horizons_hours": list(HORIZONS), "origin_stride_hours": stride,
        "raw_infinite_counts": {c:int(infinite[:,:,i].sum()) for i,c in enumerate(COLUMNS)},
        "raw_negative_pollution_counts": {c:int(negative[:,:,i].sum()) for i,c in enumerate(COLUMNS[:6])},
        "raw_missing_counts": {c:int(np.isnan(raw[:,:,i]).sum()) for i,c in enumerate(COLUMNS)},
        "split_boundaries": {k:list(v) for k,v in boundaries.items()},
        "sample_counts": {k:len(v) for k,v in samples.items()},
        "train_feature_fallback_medians": {c:float(median[i]) for i,c in enumerate(COLUMNS)},
    }
    if not np.isfinite(x).all():
        raise ValueError("nonfinite processed features; inspect input magnitudes")
    for name,s in samples.items():
        a,b=boundaries[name]
        assert (dates[s.origins] >= pd.Timestamp(a)).all()
        assert (dates[s.origins+max(HORIZONS)] < pd.Timestamp(b)).all()
    return Dataset(x,filled[:,:,0],dates,names,COLUMNS+[c+"_missing" for c in COLUMNS]+
        ["hour_sin","hour_cos","day_sin","day_cos"]+["site_"+n for n in names],
        samples,train_y.mean(axis=0),np.maximum(train_y.std(axis=0),1e-5),audit,lookback)
