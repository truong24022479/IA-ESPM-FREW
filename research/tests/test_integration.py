"""End-to-end: pipeline outputs, scoring service and REST API on a sample of the US data."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from iaesp.pipeline import load_bundle
from riskradar.api import create_app
from riskradar.scoring import ScoringError, _pct_rank, score_firm, symbolize_history


def test_pipeline_writes_artefacts(tiny_outputs):
    for f in [
        "REPORT.md",
        "results.json",
        "metrics_test.csv",
        "esp_industry_aware.csv",
        "model_bundle.pkl",
        "predictions.csv.gz",
        "panel.csv.gz",
        "figures/05_roc_pr.png",
    ]:
        assert (tiny_outputs / f).exists(), f
    res = json.loads((tiny_outputs / "results.json").read_text(encoding="utf-8"))
    t = pd.read_csv(tiny_outputs / "metrics_test.csv").set_index("model")
    assert t["ROC-AUC"].between(0.5, 1).all()
    assert res["mining"]["n_esp_ia"] > 0


IND = "Other Manufacturing"


def _history(industry_medians, bad=False):
    """Median firm vs. a firm whose leverage rises, then market value / liabilities collapses and losses appear."""
    hist = []
    for i, y in enumerate([2016, 2017, 2018]):
        r = dict(industry_medians)
        if bad and i >= 1:
            r.update(leverage=r["leverage"] * 1.4, retained_to_assets=r["retained_to_assets"] - 0.4)
        if bad and i == 2:
            r.update(
                leverage=r["leverage"] * 1.3,
                market_to_liab=r["market_to_liab"] * 0.15,
                roa=r["roa"] - 0.15,
                net_margin=r["net_margin"] - 0.2,
                ebitda_to_liab=r["ebitda_to_liab"] - 0.2,
            )
        hist.append({"year": y, "ratios": r})
    return hist


def test_scoring_ranks_deteriorating_firm_higher(tiny_outputs):
    b = load_bundle(tiny_outputs)
    med = b["peers"][b["peers"].industry == IND][b["cfg"].ratios].median().to_dict()
    good = score_firm(b, IND, _history(med))
    bad = score_firm(b, IND, _history(med, bad=True))
    assert bad["probability"] > good["probability"]
    assert len(bad["matched_patterns"]) >= len(good["matched_patterns"])
    with pytest.raises(ScoringError):
        score_firm(b, "Nowhere", _history(med))
    with pytest.raises(ScoringError):
        score_firm(b, IND, _history(med)[:1])
    far_apart = [{"year": 2008, "ratios": med}, {"year": 2018, "ratios": med}]
    with pytest.raises(ScoringError, match="within"):  # only one year falls inside the window
        score_firm(b, IND, far_apart)


def test_scoring_reproduces_training_symbols(tiny_outputs):
    """Train/serve parity: a panel firm scored through the API path (with its own rows taken out
    of the peer table, since the scorer adds the firm back in) gets the same events as in training."""
    b = load_bundle(tiny_outputs)
    cfg, vocab = b["cfg"], b["vocab"]
    panel = pd.read_csv(tiny_outputs / "panel.csv.gz")
    assert len(panel) == len(b["peers"])
    big = panel.groupby(["industry", "year"])["firm_id"].transform("size") >= 2 * cfg.min_peer_group
    runs = panel[big & panel[cfg.ratios].notna().all(axis=1)].groupby("firm_id")["year"].agg(["min", "max", "size"])
    checked = 0
    for fid in runs[(runs["size"] >= 3) & (runs["max"] - runs["min"] == runs["size"] - 1)].index[:5]:
        rows = panel[panel["firm_id"] == fid].sort_values("year").tail(3)
        peers = b["peers"].drop(index=b["peers"].index[(panel["firm_id"] == fid).to_numpy()])
        history = [{"year": int(r.year), "ratios": {k: float(r[k]) for k in cfg.ratios}} for _, r in rows.iterrows()]
        _, timeline = symbolize_history({**b, "peers": peers}, rows["industry"].iloc[0], history)
        for (_, r), step in zip(rows.iterrows(), timeline, strict=True):
            expected = {v for v in vocab if bool(r[v])}
            got = set(step["events"])
            if step is timeline[0]:  # the year before the window was not given: no change events
                expected = {e for e in expected if not e.endswith(("_up", "_dn"))}
            assert got == expected, (fid, int(r.year), got ^ expected)
        checked += 1
    assert checked >= 3


def test_api_endpoints(tiny_outputs):
    c = TestClient(create_app(str(tiny_outputs)))
    s = c.get("/api/summary").json()
    assert s["industries"] and s["years"]
    for path in [
        "/api/health",
        "/api/metrics",
        "/api/lead-time",
        "/api/analysis",
        "/api/model",
        f"/api/dashboard?year={s['years'][-1]}",
        "/api/patterns/strata",
        "/api/lab/data",
        "/api/lab/mining",
        "/api/lab/contrast",
        "/api/lab/models",
        "/api/lab/experiments",
        f"/api/patterns?stratum={s['industries'][0]}&multi_step=true",
        "/api/ratios",
        "/api/figures",
        f"/api/watchlist?year={s['years'][-1]}",
        "/",
        "/static/js/app.js",
        "/docs",
    ]:
        assert c.get(path).status_code == 200, path
    wl = c.get(f"/api/watchlist?year={s['years'][-1]}&limit=5").json()
    fid = wl["items"][0]["firm_id"]
    f = c.get(f"/api/firms/{fid}").json()
    assert f["firm_id"] == fid and f["windows"]
    assert c.get("/api/firms/does-not-exist").status_code == 404
    # the app serves exactly one model, the deployed one
    assert s["served_models"] == [s["deployed"]]
    d = c.get(f"/api/dashboard?year={s['years'][-1]}").json()
    assert d["n_firms"] == sum(r["firms"] for r in d["by_industry"]) == sum(b["n"] for b in d["risk_hist"])
    assert 0 <= d["n_caught"] <= min(d["n_alarms"], d["n_distressed"])
    assert c.get("/api/watchlist?year=2015&model=nope").status_code == 404
    lab = c.get("/api/lab/contrast").json()
    assert lab["funnel"][-1]["pairs"] == lab["n_esp"]  # the filter funnel ends at the ESP table
    med = c.get("/api/ratios").json()["industry_medians"][IND]
    r = c.post("/api/score", json={"industry": IND, "history": _history(med, bad=True)})
    assert r.status_code == 200 and 0 <= r.json()["probability"] <= 1
    assert c.post("/api/score", json={"industry": "Mars", "history": _history(med)}).status_code == 422


def test_pct_rank_matches_training_rank():
    """The scorer's percentile = pandas rank(pct=True) of the firm placed among its peers (ties averaged)."""
    rng = np.random.default_rng(0)
    for _ in range(500):
        v = pd.Series(rng.integers(0, 6, rng.integers(1, 12)).astype(float))
        x = float(rng.integers(0, 6))
        ref = pd.concat([v, pd.Series([x])], ignore_index=True).rank(pct=True).iloc[-1]
        assert np.isclose(_pct_rank(v, x), ref)
