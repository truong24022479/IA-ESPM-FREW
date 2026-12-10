"""E11 helpers: rank p-value of the random-partition test, point differences of paired comparisons."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from iaesp.followup import _paired_point, rank_p


def test_rank_p_never_zero_and_counts_ties():
    n_ge, p = rank_p([0.07, 0.08, 0.09], 0.10)
    assert n_ge == 0 and p == 1 / 4
    n_ge, p = rank_p([0.07, 0.10, 0.12], 0.10)  # a tie counts against the real partition
    assert n_ge == 2 and p == 3 / 4
    assert rank_p(np.full(100, 0.05), 0.10)[1] == 1 / 101


def test_paired_point_difference_matches_metric():
    rng = np.random.default_rng(3)
    n_firms, per = 200, 3
    meta = pd.DataFrame({"firm_id": np.repeat(np.arange(n_firms), per)})
    y = np.zeros(n_firms * per, int)
    y[rng.choice(len(y), 40, replace=False)] = 1
    meta["y"] = y
    a = (y + rng.random(len(y))) / 2  # informative
    b = rng.random(len(y))  # noise
    tab = _paired_point(meta, {"A": a, "B": b}, "A", seed=1)
    row = tab.iloc[0]
    assert row["reference"] == "A" and row["versus"] == "B"
    want = average_precision_score(y, a) - average_precision_score(y, b)
    assert abs(row["point_diff"] - want) < 1e-12
    assert row["lo"] <= row["point_diff"] <= row["hi"]
    assert row["lo"] > 0  # an informative score beats noise
