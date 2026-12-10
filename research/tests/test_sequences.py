import numpy as np
import pandas as pd

from iaesp.config import Config
from iaesp.protocol import windows
from iaesp.sequences import build_windows
from iaesp.symbolize import _peer_rank, winsorize


def _panel():
    rows = []
    # firm 1 fails in 2010; firm 2 never fails and is observed to 2012; firm 3 leaves in 2008 (censored)
    for y in range(2004, 2011):
        rows.append((1, y, "A", int(y == 2010)))
    for y in range(2004, 2013):
        rows.append((2, y, "A", 0))
    for y in range(2004, 2009):
        rows.append((3, y, "A", 0))
    return pd.DataFrame(rows, columns=["firm_id", "year", "industry", "distress"])


def test_labels_horizon_and_censoring():
    p = _panel()
    items = np.eye(3, dtype=bool)[p["year"].to_numpy() % 3]
    cfg = Config(window=3, horizon=2, min_history=1, train_end=2007, valid_end=2009)
    ws = build_windows(p, items, ["a", "b", "c"], cfg)
    m = ws.meta.set_index(["firm_id", "t"])
    assert m.loc[(1, 2009), "y"] == 1 and m.loc[(1, 2008), "y"] == 1  # 1-2 years before failure
    assert m.loc[(1, 2007), "y"] == 0  # 3 years before: outside horizon
    assert (1, 2010) not in m.index  # the failure year is not an observation
    assert (2, 2011) not in m.index  # outcome beyond the data: censored
    assert (3, 2007) not in m.index  # firm left before t+h: censored
    assert m.loc[(2, 2010), "y"] == 0


def test_outcome_lag_extends_known_outcomes():
    """US data: a firm's last statement already tells whether it filed the next year (lag = 1)."""
    p = _panel()
    p = pd.concat([p, pd.DataFrame([(4, 2013, "A", 1)], columns=p.columns)])  # files in 2013, last statement 2012
    for y in range(2008, 2013):
        p = pd.concat([p, pd.DataFrame([(4, y, "A", 0)], columns=p.columns)])
    p = p.sort_values(["firm_id", "year"]).reset_index(drop=True)
    items = np.eye(3, dtype=bool)[p["year"].to_numpy() % 3]
    base = dict(window=3, horizon=2, min_history=1)
    m0 = build_windows(p, items, ["a", "b", "c"], Config(**base)).meta.set_index(["firm_id", "t"])
    m1 = build_windows(p, items, ["a", "b", "c"], Config(**base, outcome_lag=1)).meta.set_index(["firm_id", "t"])
    assert m1.loc[(4, 2011), "y"] == 1  # filing in 2013 is known from the last statement
    assert (4, 2012) not in m1.index  # t + h = 2014 is past the data, even though the label would be 1
    assert (2, 2011) not in m0.index and m1.loc[(2, 2011), "y"] == 0  # alive firm: 2012 statement covers 2013
    assert (2, 2012) not in m1.index  # 2014 is still unknown
    assert (3, 2007) not in m0.index and (3, 2007) in m1.index  # last statement 2008 -> known through 2009
    assert (3, 2008) not in m1.index


def test_censored_year_drops_positives_too():
    """At the end of the data only failures are known; keeping them (and not the survivors) would
    make the last observation year 100% positive and add only easy 1-year-ahead cases."""
    p = _panel()
    p = pd.concat([p, pd.DataFrame([(5, y, "A", int(y == 2012)) for y in range(2006, 2013)], columns=p.columns)])
    p = p.sort_values(["firm_id", "year"]).reset_index(drop=True)
    items = np.eye(3, dtype=bool)[p["year"].to_numpy() % 3]
    m = build_windows(p, items, ["a", "b", "c"], Config(window=3, horizon=2, min_history=1, outcome_lag=1)).meta
    assert m["t"].max() + 2 <= p["year"].max()  # every window has its full horizon inside the data
    assert m.loc[m["firm_id"] == 5, "t"].max() == 2010  # (5, 2011) would be y = 1 but its horizon ends in 2013
    assert m.groupby("t")["y"].mean().max() < 1


def test_windows_never_see_the_future():
    p = _panel()
    items = np.eye(3, dtype=bool)[p["year"].to_numpy() % 3]
    cfg = Config(window=3, horizon=2, min_history=1)
    ws = build_windows(p, items, ["a", "b", "c"], cfg)
    years = p["year"].to_numpy()
    for i, t in enumerate(ws.meta["t"]):
        r = ws.rows[i]
        assert all(years[j] <= t for j in r if j >= 0)
        assert years[r[-1]] == t  # right-aligned at t


def test_train_only_winsorization_ignores_later_years():
    df = pd.DataFrame({"industry": "A", "year": [2000] * 100 + [2020] * 100, "x": list(range(100)) + [10_000] * 100})
    cfg = Config(ratios=("x",), winsor_q=0.05)
    early = winsorize(df, cfg, until=2010)
    assert early["x"].max() == np.quantile(range(100), 0.95)  # bounds from 2000 only
    assert winsorize(df, cfg)["x"].max() == 10_000  # all-years bounds are pulled up by 2020


def test_purging_keeps_only_fully_observed_labels():
    p = _panel()
    items = np.eye(3, dtype=bool)[p["year"].to_numpy() % 3]
    d = dict(panel=p, items_ia=items, items_gl=items, vocab=["a", "b", "c"])
    cfg = Config(window=3, horizon=2, min_history=1, train_end=2007, valid_end=2009)
    S, _ = windows(d, cfg, purge=("train", "valid"))
    assert (S["train"].meta["t"] + 2 <= 2007).all() and (S["valid"].meta["t"] + 2 <= 2009).all()
    S0, _ = windows(d, cfg)
    assert len(S["test"].meta) == len(S0["test"].meta)  # the test windows are untouched
    assert S0["train"].meta["t"].max() == 2007 > S["train"].meta["t"].max()


def test_peer_rank_is_industry_relative_with_backoff():
    df = pd.DataFrame(
        {
            "industry": ["A"] * 40 + ["B"] * 40 + ["C"] * 5,
            "year": 2020,
            "x": list(range(40)) + list(range(100, 140)) + [0, 1, 2, 3, 4],
        }
    )
    ind = _peer_rank(df, "x", "industry", min_peer=30)
    glob = _peer_rank(df, "x", "global", min_peer=30)
    assert ind.iloc[0] == ind.iloc[40]  # lowest of A and lowest of B rank the same within industry
    assert glob.iloc[0] < glob.iloc[40]  # but not globally
    assert np.allclose(ind.iloc[80:], glob.iloc[80:])  # industry C is too small -> backs off to year-wide rank
