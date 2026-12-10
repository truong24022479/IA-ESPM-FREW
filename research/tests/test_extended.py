"""E10 helpers: permutation test, Holm adjustment, hierarchical model nesting, run manifest."""

import json

import numpy as np
import pandas as pd

from iaesp.extended import HierESPLogit, holm, permutation_test


def test_holm_adjustment():
    adj = holm(np.array([0.01, 0.04, 0.03]))
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06])
    assert holm(np.array([0.6, 0.9])).max() == 1.0


def test_permutation_test_null_and_signal():
    rng = np.random.default_rng(0)
    n_firms, per = 300, 4
    meta = pd.DataFrame({"firm_id": np.repeat(np.arange(n_firms), per)})
    y = np.zeros(n_firms * per, int)
    y[rng.choice(len(y), 60, replace=False)] = 1
    meta["y"] = y
    noise = rng.random(len(y))
    same = permutation_test(meta, noise, noise, 200, 1)
    assert same["diff"] == 0 and same["p_two_sided"] == 1.0
    good = y + 0.5 * rng.random(len(y))  # ranks positives first
    res = permutation_test(meta, good, noise, 200, 1)
    assert res["diff"] > 0.5 and res["p_two_sided"] < 0.01
    assert res["null_q025"] < 0 < res["null_q975"]


def test_hierarchical_nests_pooled_model(tiny_outputs):
    from iaesp.experiments import _windows, load_context
    from iaesp.models import ESPLogit, ESPMiner

    ctx = load_context(tiny_outputs)
    cfg = ctx["cfg"]
    S, _ = _windows(ctx, cfg)
    tr, va = S["train"], S["valid"]
    pooled, ia = ESPMiner(cfg, False).fit(tr), ESPMiner(cfg, True).fit(tr)
    base = ESPLogit(cfg, pooled, "pooled").fit(tr).predict(va)
    flat = HierESPLogit(cfg, pooled, ia, cfg.top_k, 0, 0.0).fit(tr).predict(va)
    np.testing.assert_allclose(flat, base, atol=1e-4)
    hier = HierESPLogit(cfg, pooled, ia, cfg.top_k, 5, 0.5).fit(tr)
    assert len(hier.patterns) >= len(pooled.selected) and np.isfinite(hier.predict(va)).all()


def test_manifest_hashes_outputs(tiny_outputs):
    from iaesp.manifest import sha256, write

    m = json.loads(write(tiny_outputs).read_text(encoding="utf-8"))
    assert m["files"]["results.json"]["sha256"] == sha256(tiny_outputs / "results.json")
    assert m["data"]["sha256"] and m["packages"]["numpy"]
