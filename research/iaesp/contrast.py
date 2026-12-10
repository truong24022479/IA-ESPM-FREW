"""From frequent patterns to *statistically valid, non-redundant, industry-aware*
emerging sequential patterns (ESPs).

For pattern P and stratum g (an industry, or ALL):
  supp+_g = share of distressed sequences in g containing P
  supp-_g = share of healthy sequences in g containing P
  GR_g    = supp+_g / supp-_g                       (growth rate, Dong & Li 1999)

Industry-aware refinements
  * Bayesian shrinkage: small industries have few distressed firms, so raw GR_g is
    noisy.  Supports are shrunk toward the pooled (ALL) support with a Beta prior of
    strength m:  s_g = (count_g + m * s_ALL) / (n_g + m).
  * Significance: one-sided Fisher exact test per (P, g), Benjamini-Hochberg FDR over
    *all* tests (patterns x strata) -> controls false discoveries from the huge
    search space.
  * Productivity (non-redundancy): P is kept in g only if GR_g(P) exceeds the GR_g
    of every mined immediate sub-pattern by `productive_margin`.
  * Heterogeneity: Cochran's Q test on per-industry log odds ratios separates
    UNIVERSAL patterns (same effect everywhere) from INDUSTRY-SPECIFIC ones.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .miner import MiningResult, fmt


def bh_fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    flat = p.ravel()
    order = np.argsort(flat)
    ranked = flat[order] * len(flat) / np.arange(1, len(flat) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(flat)
    out[order] = np.minimum(q, 1)
    return out.reshape(p.shape)


def _subpatterns(p):
    """Immediate sub-patterns: drop one item (dropping an itemset if it becomes empty)."""
    out = []
    for i, e in enumerate(p):
        for j in range(len(e)):
            ne = e[:j] + e[j + 1 :]
            q = p[:i] + ((ne,) if ne else ()) + p[i + 1 :]
            if q:
                out.append(q)
    return out


def contrast(res: MiningResult, shrink_m: float, productive_margin: float) -> dict[str, np.ndarray]:
    C = res.counts.astype(float)
    T = res.totals.astype(float)
    neg, pos = C[:, 0::2], C[:, 1::2]  # (P, G) with last column = ALL
    n0, n1 = T[0::2], T[1::2]
    # pooled supports with a tiny Laplace correction
    s1_all = (pos[:, -1] + 0.5) / (n1[-1] + 1)
    s0_all = (neg[:, -1] + 0.5) / (n0[-1] + 1)
    if shrink_m > 0:
        s1 = (pos + shrink_m * s1_all[:, None]) / (n1 + shrink_m)
        s0 = (neg + shrink_m * s0_all[:, None]) / (n0 + shrink_m)
    else:  # no shrinkage: plain Laplace smoothing
        s1, s0 = (pos + 0.5) / (n1 + 1), (neg + 0.5) / (n0 + 1)
    s1[:, -1], s0[:, -1] = s1_all, s0_all
    gr = s1 / s0

    # one-sided Fisher exact test == hypergeometric upper tail
    N = n0 + n1
    pval = stats.hypergeom.sf(pos - 1, N[None, :], (pos + neg), n1[None, :])
    pval = np.where(n1[None, :] > 0, pval, 1.0)
    qval = bh_fdr(pval)

    # productivity vs immediate sub-patterns
    index = {p: k for k, p in enumerate(res.patterns)}
    productive = np.ones_like(gr, dtype=bool)
    for k, p in enumerate(res.patterns):
        for q in _subpatterns(p):
            kq = index.get(q)
            if kq is not None:
                productive[k] &= gr[k] > gr[kq] * (1 + productive_margin)

    # Cochran's Q on log odds ratios across industries (exclude ALL)
    a, b = pos[:, :-1] + 0.5, neg[:, :-1] + 0.5
    c, d = (n1[:-1] - pos[:, :-1]) + 0.5, (n0[:-1] - neg[:, :-1]) + 0.5
    lor = np.log(a * d / (b * c))
    w = 1 / (1 / a + 1 / b + 1 / c + 1 / d)
    if lor.shape[1] >= 2:
        pooled = (w * lor).sum(1) / w.sum(1)
        Q = (w * (lor - pooled[:, None]) ** 2).sum(1)
        p_het = stats.chi2.sf(Q, df=lor.shape[1] - 1)
    else:  # industry-agnostic run: no heterogeneity test
        p_het = np.ones(len(C))
    return dict(
        s1=s1, s0=s0, gr=gr, pval=pval, qval=qval, productive=productive, lor=lor, p_het=p_het, raw_pos=pos, raw_neg=neg
    )


def esp_table(res: MiningResult, st: dict, min_gr: float, alpha: float, min_sup: float) -> pd.DataFrame:
    """Long table: one row per (pattern, stratum) that qualifies as an ESP."""
    G = len(res.groups)
    n1 = res.totals[1::2]
    recs = []
    for g in range(G):
        ok = (
            (st["gr"][:, g] >= min_gr)
            & (st["qval"][:, g] <= alpha)
            & st["productive"][:, g]
            & (st["raw_pos"][:, g] >= max(min_sup * n1[g], 1))
        )
        for k in np.flatnonzero(ok):
            gr = st["gr"][k, g]
            recs.append(
                dict(
                    pid=int(k),
                    stratum=res.groups[g],
                    pattern=fmt(res.patterns[k], res.vocab),
                    length=sum(len(e) for e in res.patterns[k]),
                    n_elements=len(res.patterns[k]),
                    supp_pos=st["s1"][k, g],
                    supp_neg=st["s0"][k, g],
                    gr=gr,
                    strength=gr / (gr + 1) * st["s1"][k, g],  # CAEP pattern strength
                    q=st["qval"][k, g],
                    p_het=st["p_het"][k],
                    count_pos=int(st["raw_pos"][k, g]),
                    count_neg=int(st["raw_neg"][k, g]),
                )
            )
    df = pd.DataFrame(recs)
    if df.empty:
        return df
    # pattern type
    sig_ind = df[df["stratum"] != "ALL"].groupby("pid")["stratum"].nunique()
    n_ind = G - 1

    def kind(r):
        k = sig_ind.get(r.pid, 0)
        if r.p_het >= alpha and k >= max(2, n_ind // 2):
            return "universal"
        if r.stratum != "ALL" and k == 1:
            return "industry-specific"
        return "shared" if k >= 2 else "pooled-only"

    df["type"] = df.apply(kind, axis=1)
    return df.sort_values(["stratum", "strength"], ascending=[True, False]).reset_index(drop=True)
