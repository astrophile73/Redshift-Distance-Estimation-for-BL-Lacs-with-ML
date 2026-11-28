"""Config loading and run provenance (what was run, on which inputs, with which software)."""

from __future__ import annotations

import datetime as _dt
import hashlib
import importlib
import json
import platform
import subprocess
from pathlib import Path

PACKAGES = ["numpy", "pandas", "astropy", "scipy", "sklearn", "xgboost", "matplotlib"]


def find_root(start: Path | None = None) -> Path:
    """Repository root: the first parent directory that contains ``config/``."""
    p = (start or Path.cwd()).resolve()
    for cand in [p, *p.parents]:
        if (cand / "config").is_dir() and (cand / "src" / "blazarz").is_dir():
            return cand
    raise FileNotFoundError("could not locate the repository root (no config/ and src/blazarz/)")


def load_config(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package_versions() -> dict:
    out = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = importlib.import_module(name).__version__
        except Exception:  # pragma: no cover
            out[name] = "not installed"
    return out


def git_commit(root: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"],
            cwd=root, capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(
            ["git", "-c", f"safe.directory={root.as_posix()}", "status", "--porcelain"],
            cwd=root, capture_output=True, text=True, timeout=10)
        commit = res.stdout.strip() or "unknown"
        return commit + ("+uncommitted-changes" if dirty.stdout.strip() else "")
    except Exception:
        return "unknown"


def write_manifest(root: Path, config: dict, config_path, inputs: dict, outputs: list, extra=None):
    """Write ``run_manifest.json`` next to the results."""
    manifest = {
        "run_name": config["run_name"],
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(root),
        "config_file": str(Path(config_path).resolve().relative_to(root).as_posix()),
        "config": config,
        "inputs_sha256": {k: sha256(root / v) for k, v in inputs.items()},
        "outputs": sorted(outputs),
        "software": package_versions(),
    }
    if extra:
        manifest.update(extra)
    out = root / config["outputs"]["results_dir"] / "run_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return out
