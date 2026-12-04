import numpy as np
from scipy import stats

from iaesp.contrast import _subpatterns, bh_fdr, contrast, esp_table
from iaesp.miner import mine


def test_bh_fdr_matches_reference():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    # reference values (Benjamini & Hochberg step-up, monotone)
    n = len(p)
    ref = np.minimum.accumulate((p * n / np.arange(1, n + 1))[::-1])[::-1]
    assert np.allclose(bh_fdr(p), np.minimum(ref, 1))
    assert np.all(bh_fdr(p) >= p)


def test_subpatterns_drop_one_item():
    p = ((1, 2), (3,))
    assert set(_subpatterns(p)) == {((2,), (3,)), ((1,), (3,)), ((1, 2),)}


def _toy_db(seed=0, n=600):
    """Toy database: item 0 then item 1 (in order) occurs in every positive of group 0 only."""
    rng = np.random.default_rng(seed)
    X = rng.random((n, 3, 4)) < 0.1
    y = (rng.random(n) < 0.3).astype(int)
    g = rng.integers(0, 2, n)
    hit = (y == 1) & (g == 0)
    X[hit, 0, 0] = True
    X[hit, 1, 1] = True
    return X, y, g


def test_group_specific_pattern_is_significant_and_industry_specific():
    X, y, g = _toy_db()
    res = mine(
        X,
        y,
        g,
        ["A", "B"],
        [f"i{j}" for j in range(4)],
        min_sup=0.2,
        min_count=5,
        max_items=2,
        max_gap=1,
        verbose=False,
    )
    st = contrast(res, shrink_m=10, productive_margin=0.1)
    k = res.patterns.index(((0,), (1,)))
    assert st["gr"][k, 0] > 5  # strong in group A
    assert st["qval"][k, 0] < 1e-6
    assert st["qval"][k, 1] > 0.05  # not in group B
    assert st["p_het"][k] < 1e-3  # heterogeneous across groups (Cochran's Q)
    t = esp_table(res, st, min_gr=3, alpha=0.05, min_sup=0.2)
    row = t[(t.pattern == "{i0} -> {i1}") & (t.stratum == "A")]
    assert len(row) == 1 and row.iloc[0]["type"] == "industry-specific"


def test_fisher_pvalue_equals_scipy():
    X, y, g = _toy_db(1)
    res = mine(X, y, g, ["A", "B"], [f"i{j}" for j in range(4)], 0.2, 5, 2, 1, verbose=False)
    st = contrast(res, 0, 0.1)
    k = res.patterns.index(((0,), (1,)))
    a, b = res.counts[k, 1], res.counts[k, 0]  # group A pos, neg
    n1, n0 = res.totals[1], res.totals[0]
    ref = stats.fisher_exact([[a, n1 - a], [b, n0 - b]], alternative="greater").pvalue
    assert np.isclose(st["pval"][k, 0], ref)
