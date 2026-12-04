"""Preprocessing + industry-aware symbolization of firm-years into event itemsets.

A raw ratio is only "bad" relative to comparable firms.  For every ratio we compute
the percentile rank of (a) its level and (b) its YoY change *within the same
industry and year* (peer group).  Extreme ranks become symbolic events:

    LEV_hi  leverage in the top 20% of its industry-year peers
    LEV_up  leverage rose more than 80% of its industry-year peers
    ROA_lo / ROA_dn  analogous on the low side

mode="global" ranks against all firms of the year instead (the ablation that shows
why industry awareness matters).  Peer groups smaller than `min_peer_group`
back off to the year-wide ranking.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import RATIOS, Config


def winsorize(df: pd.DataFrame, cfg: Config, until: int | None = None) -> pd.DataFrame:
    """Clip each ratio at its industry's [q, 1-q] quantiles.  With `until`, the quantiles
    come from years <= until only (the training years), so no later year shapes them."""
    df = df.copy()
    q = cfg.winsor_q
    for r in cfg.ratios:
        if until is None:
            lo = df.groupby("industry")[r].transform(lambda s: s.quantile(q))
            hi = df.groupby("industry")[r].transform(lambda s: s.quantile(1 - q))
        else:
            b = df[df["year"] <= until].groupby("industry")[r].quantile([q, 1 - q]).unstack()
            lo, hi = df["industry"].map(b[q]), df["industry"].map(b[1 - q])
        df[r] = df[r].clip(lo, hi, axis=0)
    return df


def add_changes(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """YoY change, only between consecutive fiscal years of the same firm."""
    df = df.sort_values(["firm_id", "year"]).copy()
    g = df.groupby("firm_id")
    consecutive = g["year"].diff().eq(1)
    for r in cfg.ratios:
        df[f"d_{r}"] = g[r].diff().where(consecutive)
    return df


def _peer_rank(df: pd.DataFrame, col: str, mode: str, min_peer: int) -> pd.Series:
    year_rank = df.groupby("year")[col].rank(pct=True)
    if mode == "global":
        return year_rank
    keys = [df["industry"], df["year"]]
    ind_rank = df.groupby(keys)[col].rank(pct=True)
    size = df.groupby(keys)[col].transform("count")
    return ind_rank.where(size >= min_peer, year_rank)


def symbolize(df: pd.DataFrame, cfg: Config, mode: str = "industry") -> tuple[np.ndarray, list[str]]:
    """Return a boolean item matrix (n_rows, n_items) aligned with df, and the vocabulary."""
    cols, vocab = [], []
    for r in cfg.ratios:
        code = RATIOS.get(r, r.upper())
        pr = _peer_rank(df, r, mode, cfg.min_peer_group)
        cols += [pr <= cfg.low_q, pr >= cfg.high_q]
        vocab += [f"{code}_lo", f"{code}_hi"]
        if cfg.use_change_items:
            pc = _peer_rank(df, f"d_{r}", mode, cfg.min_peer_group)
            cols += [pc <= cfg.low_q, pc >= cfg.high_q]
            vocab += [f"{code}_dn", f"{code}_up"]
    mat = np.column_stack([c.fillna(False).to_numpy(bool) for c in cols])
    return mat, vocab


def industry_relative_z(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Industry-year robust z-scores (median/IQR) for the strong raw-feature baseline."""
    out = pd.DataFrame(index=df.index)
    keys = [df["industry"], df["year"]]
    for r in cfg.ratios:
        med = df.groupby(keys)[r].transform("median")
        iqr = df.groupby(keys)[r].transform(lambda s: s.quantile(0.75) - s.quantile(0.25))
        out[f"z_{r}"] = ((df[r] - med) / iqr.replace(0, np.nan)).clip(-5, 5)
    return out
