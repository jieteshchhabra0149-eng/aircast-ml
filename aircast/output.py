"""Protect recorded benchmark/audit results from accidental rerun overwrites."""
from pathlib import Path


def require_new_path(path):
    """Reject existing objects, including broken symlinks, before expensive work."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"output already exists: {path}; choose a fresh --out path")
    return path


def reserve_run_directory(path):
    """Reserve a new directory before preprocessing or training starts."""
    path = require_new_path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_new_report(path, payload):
    """Exclusive creation closes the check/write race for audit outputs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)
