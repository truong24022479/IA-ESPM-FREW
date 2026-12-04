"""Real-data adapters: download a public source and write a firm-year CSV in the
schema `data_io.load` expects (firm_id, year, industry, <ratios>, distress).

    iaesp data us        # US listed companies 1999-2018 (NYSE + NASDAQ)
"""

from __future__ import annotations

from pathlib import Path

from ..config import DATA_DIR
from . import us

REGISTRY = {"us": us}


def config_overrides(name: str) -> dict:
    """Dataset-specific Config fields (split years, mining support)."""
    return dict(REGISTRY[name].CONFIG)


def prepare(name: str, data_dir: str | Path = DATA_DIR, refresh: bool = False) -> Path:
    if name not in REGISTRY:
        raise KeyError(f"unknown dataset {name!r}; available: {sorted(REGISTRY)}")
    return REGISTRY[name].prepare(Path(data_dir), refresh=refresh)
