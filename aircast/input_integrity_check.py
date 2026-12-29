"""Reproduce pre-test feature parity against the previous portfolio review."""
import hashlib
import io
import subprocess
import sys
import types
from urllib.request import urlopen

import numpy as np

from .data import DATA_SHA256, DATA_URL, prepare, read_stations

BASELINE = "405e159fee2ebb06f04c1b2b805076b0ee870285"


def main():
    with urlopen(DATA_URL, timeout=120) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != DATA_SHA256:
        raise ValueError("UCI archive SHA-256 mismatch")
    frames = read_stations(io.BytesIO(payload))
    # prepare requires samples in each split; replace the entire test period
    # with constant placeholders rather than process the genuine held-out data.
    for frame in frames.values():
        frame.loc["2016-09-01":, :] = 10.0
    old = types.ModuleType("old_aircast_data")
    sys.modules[old.__name__] = old
    exec(subprocess.check_output(["git", "show", f"{BASELINE}:aircast/data.py"]), old.__dict__)
    before, after = old.prepare(frames), prepare(frames)
    keep = after.timestamps < "2016-09-01"
    np.testing.assert_array_equal(before.x[:, keep, :], after.x[:, keep, :])
    np.testing.assert_array_equal(before.target_mean, after.target_mean)
    np.testing.assert_array_equal(before.target_std, after.target_std)
    for name in ("train", "validation", "calibration"):
        for attr in ("stations", "origins", "y"):
            np.testing.assert_array_equal(getattr(before.samples[name], attr),
                                          getattr(after.samples[name], attr))
    print("Archive SHA256:", DATA_SHA256)
    print("Stations:", len(frames), "historical rows before heldout:", int(keep.sum()) * len(frames))
    print("Train, validation, calibration sample counts:",
          [len(after.samples[n]) for n in ("train", "validation", "calibration")])
    print("All pre-test feature values, training target statistics and pre-test labels exactly identical to baseline")
    print("Infinite counts:", after.audit["raw_infinite_counts"])
    print("Negative pollution counts:", after.audit["raw_negative_pollution_counts"])


if __name__ == "__main__":
    main()
