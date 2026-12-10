"""Score a firm that is not in the panel: its yearly ratios -> risk probability from the deployed
model (B2, gradient boosting on the ratios and their lags) -> alarm flag; the ratios are also turned
into industry-relative events and matched against the emerging sequential patterns shown next to the alarm.

The firm's ratios are ranked against the stored peer distribution of its industry in the
same fiscal year (or the nearest year available).  The firm is placed among its peers before
ranking, which is what `pandas.rank(pct=True)` does in training, where every firm is part of
its own industry-year group.

Model choice: on validation B2 and M4 are nearly tied (PR-AUC .182 vs .184); B2 is served
because it is simpler (no pattern mining needed to score).  The matched ESPs shown next to
the score are related signals, not inputs of B2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from iaesp.config import RATIOS
from iaesp.sequences import Windows

REF_MODEL = "B2 GBDT-Raw+Lags"


class ScoringError(ValueError):
    pass


def _pct_rank(values: pd.Series, x: float) -> float:
    """Percentile rank of x among `values` plus x itself (average rank for ties)."""
    v = values.dropna().to_numpy()
    if len(v) == 0 or x is None or np.isnan(x):
        return np.nan
    less, equal = (v < x).sum(), (v == x).sum()
    return (less + 1 + equal / 2) / (len(v) + 1)  # = pandas rank(pct=True, method='average') with x added


def _peer_group(peers: pd.DataFrame, industry: str, year: int, min_peer: int) -> tuple[pd.DataFrame, str, int]:
    years = peers["year"]
    ref = int(min(max(year, years.min()), years.max()))
    grp = peers[(peers["industry"] == industry) & (years == ref)]
    if len(grp) >= min_peer:
        return grp, "industry", ref
    return peers[years == ref], "market", ref


def symbolize_history(bundle: dict, industry: str, history: list[dict]) -> tuple[np.ndarray, list[dict]]:
    cfg, vocab, peers = bundle["cfg"], bundle["vocab"], bundle["peers"]
    if industry not in set(peers["industry"]):
        raise ScoringError(f"unknown industry '{industry}'; known: {sorted(peers['industry'].unique())}")
    hist = sorted(history, key=lambda h: int(h["year"]))
    years = [int(h["year"]) for h in hist]
    if len(set(years)) != len(years):
        raise ScoringError("duplicate years in history")
    by_year = {int(h["year"]): h for h in hist}  # the year before the window still gives the first change
    last_year = years[-1]
    hist = [h for h in hist if int(h["year"]) > last_year - cfg.window]  # years inside the window
    if len(hist) < cfg.min_history:
        raise ScoringError(
            f"need at least {cfg.min_history} years of ratios within the {cfg.window}-year window "
            f"{last_year - cfg.window + 1}-{last_year}"
        )
    index = {v: k for k, v in enumerate(vocab)}
    X = np.zeros((1, cfg.window, len(vocab)), dtype=bool)
    last = int(hist[-1]["year"])
    timeline = []
    for h in hist:
        y = int(h["year"])
        prev = by_year.get(y - 1)
        vals = h["ratios"]
        grp, basis, ref = _peer_group(peers, industry, y, cfg.min_peer_group)
        events = []
        for r in cfg.ratios:
            code = RATIOS.get(r, r.upper())
            x = vals.get(r)
            x = np.nan if x is None else float(x)
            pr = _pct_rank(grp[r], x)
            if pr <= cfg.low_q:
                events.append(f"{code}_lo")
            elif pr >= cfg.high_q:
                events.append(f"{code}_hi")
            if cfg.use_change_items and prev is not None:
                px = prev["ratios"].get(r)
                if px is not None and not np.isnan(x):
                    pc = _pct_rank(grp[f"d_{r}"], x - float(px))
                    if pc <= cfg.low_q:
                        events.append(f"{code}_dn")
                    elif pc >= cfg.high_q:
                        events.append(f"{code}_up")
        pos = cfg.window - 1 - (last - y)
        if pos >= 0:
            for e in events:
                if e in index:
                    X[0, pos, index[e]] = True
        timeline.append(dict(year=y, events=events, peer_basis=basis, peer_year=ref, n_peers=int(len(grp))))
    return X, timeline


def _ratio_rows(bundle: dict, industry: str, history: list[dict]) -> tuple[pd.DataFrame, np.ndarray]:
    """Mini panel of the firm's ratios (clipped to the industry's winsorisation bounds) + window row index."""
    cfg, peers = bundle["cfg"], bundle["peers"]
    ind = peers[peers["industry"] == industry]
    hist = sorted(history, key=lambda h: int(h["year"]))
    last = int(hist[-1]["year"])
    hist = [h for h in hist if int(h["year"]) > last - cfg.window]
    vals = []
    rows = -np.ones((1, cfg.window), dtype=np.int64)
    for h in hist:
        rec = {}
        for r in cfg.ratios:
            x = h["ratios"].get(r)
            x = np.nan if x is None else float(x)
            rec[r] = float(np.clip(x, ind[r].min(), ind[r].max())) if not np.isnan(x) else np.nan
        pos = cfg.window - 1 - (last - int(h["year"]))
        if pos >= 0:
            rows[0, pos] = len(vals)
        vals.append(rec)
    return pd.DataFrame(vals, columns=list(cfg.ratios)), rows


def score_firm(bundle: dict, industry: str, history: list[dict]) -> dict:
    X, timeline = symbolize_history(bundle, industry, history)
    last = max(int(h["year"]) for h in history)
    meta = pd.DataFrame({"firm_id": ["new"], "t": [last], "industry": [industry], "y": [0]})
    mini, rows = _ratio_rows(bundle, industry, history)
    ws = Windows(meta, X, rows, bundle["vocab"])
    model = bundle.get("deployed", REF_MODEL)
    p = float(bundle["gbdt"].predict(ws, mini)[0])
    thr = float(bundle["thresholds"][model])
    miner = bundle["miner"]
    M = miner.match_matrix(ws)[0]
    matched = []
    for r in miner.selected.itertuples():
        if M[miner.col_of[r.pid]] and r.stratum in (industry, "ALL"):
            matched.append(
                dict(
                    pattern=r.pattern,
                    stratum=r.stratum,
                    growth_rate=float(r.gr),
                    support_distressed=float(r.supp_pos),
                    support_healthy=float(r.supp_neg),
                    type=r.type,
                )
            )
    matched.sort(key=lambda m: -m["growth_rate"])
    return dict(
        probability=p,
        threshold=thr,
        alarm=p >= thr,
        horizon_years=bundle["cfg"].horizon,
        model=model,
        industry=industry,
        matched_patterns=matched,
        timeline=timeline,
    )
