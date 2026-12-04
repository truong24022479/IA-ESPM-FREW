"""Turn the symbolized panel into labelled, right-aligned sequence windows.

Window for (firm i, observation year t) = itemsets of years t-W+1 .. t (W = cfg.window),
right-aligned so position W-1 is always year t; missing years are empty itemsets.

Label: y = 1 if the firm's distress year D satisfies t < D <= t + horizon.
Only information up to year t is used, so the model warns 1..horizon years ahead.
Windows whose outcome is right-censored are dropped: t+horizon beyond the last year of
the data (for every window, whatever its label: keeping the positives of a censored year
while dropping its negatives would add only easy 1-year-ahead cases to the evaluation),
or the firm leaves the panel before t+horizon without distress.  `cfg.outcome_lag`
says how far past a firm's last statement its outcome is still known (US data: the
last statement carries the status of the following year, so lag = 1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config


@dataclass
class Windows:
    meta: pd.DataFrame  # firm_id, t, industry, y, ytd (years to distress), split, n_obs
    X: np.ndarray  # (n, W, n_items) bool
    rows: np.ndarray  # (n, W) index into the panel, -1 if year missing
    vocab: list[str]

    def subset(self, mask) -> Windows:
        mask = np.asarray(mask)
        return Windows(self.meta[mask].reset_index(drop=True), self.X[mask], self.rows[mask], self.vocab)


def build_windows(panel: pd.DataFrame, items: np.ndarray, vocab: list[str], cfg: Config) -> Windows:
    panel = panel.reset_index(drop=True)
    W, H = cfg.window, cfg.horizon
    dyear = panel[panel["distress"] == 1].groupby("firm_id")["year"].min()
    last_obs = panel.groupby("firm_id")["year"].max()
    max_year = panel["year"].max()

    obs = panel[panel["distress"] == 0][["firm_id", "year", "industry"]].rename(columns={"year": "t"})
    D = obs["firm_id"].map(dyear)
    ytd = D - obs["t"]
    y = ((ytd > 0) & (ytd <= H)).astype(int)
    seen = obs["firm_id"].map(last_obs) + cfg.outcome_lag >= obs["t"] + H
    known = (obs["t"] + H <= max_year) & ((y == 1) | seen)
    obs = obs.assign(y=y, ytd=ytd)[known.to_numpy()].reset_index(drop=True)

    key = pd.MultiIndex.from_arrays([panel["firm_id"], panel["year"]])
    rows = np.empty((len(obs), W), dtype=np.int64)
    for o in range(W):
        q = pd.MultiIndex.from_arrays([obs["firm_id"], obs["t"] - (W - 1 - o)])
        rows[:, o] = key.get_indexer(q)
    present = rows >= 0
    X = np.zeros((len(obs), W, items.shape[1]), dtype=bool)
    X[present] = items[rows[present]]

    obs["n_obs"] = present.sum(1)
    obs = obs[obs["n_obs"] >= cfg.min_history]
    keep = obs.index.to_numpy()
    obs = obs.reset_index(drop=True)
    obs["split"] = np.select([obs["t"] <= cfg.train_end, obs["t"] <= cfg.valid_end], ["train", "valid"], "test")
    return Windows(obs, X[keep], rows[keep], vocab)
