"""Run manifest: what produced the files in an output directory (`iaesp manifest`).

Records the Python and library versions, the configuration saved by `iaesp run`, the
SHA-256 of the input data file and of every output file, so that a reader can check that a
result directory matches the code and data they have.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

from .config import OUT_DIR

PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "pyarrow", "fastapi")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def write(out_dir: str | Path = OUT_DIR) -> Path:
    out = Path(out_dir)
    cfg = json.loads((out / "results.json").read_text(encoding="utf-8"))["config"]
    data = Path(cfg.get("data_path", ""))
    files = {}
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "manifest.json" and "logs" not in p.parts:
            files[p.relative_to(out).as_posix()] = dict(bytes=p.stat().st_size, sha256=sha256(p))
    manifest = dict(
        written=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        python=sys.version.split()[0],
        platform=platform.platform(),
        packages={k: _version(k) for k in PACKAGES},
        config=cfg,
        data=dict(path=data.as_posix(), sha256=sha256(data) if data.is_file() else None),
        files=files,
    )
    path = out / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path
