import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research"), str(ROOT / "app")]  # run without installing

from iaesp.config import Config  # noqa: E402

SAMPLE = Path(__file__).resolve().parent / "fixtures" / "us_sample.csv"


@pytest.fixture(scope="session")
def tiny_outputs(tmp_path_factory):
    """Run the whole pipeline once on a 1,200-firm sample of the US data and share its outputs."""
    from iaesp.datasets import config_overrides
    from iaesp.pipeline import run

    out = tmp_path_factory.mktemp("outputs")
    cfg = Config(data_path=str(SAMPLE), dataset="us", n_boot=20, out_dir=str(out), **config_overrides("us"))
    run(cfg, ablation=False, selection=False)
    return out
