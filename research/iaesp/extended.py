"""E10  checks that were listed as future work in the first report (`iaesp e10`).

  E10a  firm-level permutation test   an exact-style test for the main comparisons that does
                                      not rely on the bootstrap.  Under H0 (two models rank
                                      windows equally well) the two models' scores of a firm
                                      are exchangeable, so each permutation swaps, firm by
                                      firm with probability 1/2, the two models' test ranks.
                                      PR-AUC (average precision) depends on ranks only.
                                      Run on the main protocol and on E8's strict protocol;
                                      Holm correction over the comparisons of a protocol.
  E10b  stability selection           mine on 20 random halves of the training firms and
                                      count how often each selected ESP is selected again
                                      (Meinshausen & Buehlmann, 2010).  A model on the stable
                                      ESPs only, with the frequency threshold chosen on
                                      validation, is scored once on test.
  E10c  hierarchical ESP-LR           every pattern gets a shared coefficient plus one
                                      deviation per industry; deviation columns are scaled by
                                      s, so with one L2 penalty the deviations are shrunk
                                      towards the shared effect (s = 0: pooled effect only,
                                      large s: per-industry effects).  s and the pattern set
                                      are chosen on validation, test once.

Parts: p, s, h (default: all).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from . import evaluate as ev
from .config import OUT_DIR, Config
from .experiments import _windows, load_context
from .miner import match
from .models import ESPLogit, ESPMiner
from .protocol import POOLED, fit_predict, prepare, windows

M3 = "M3 IA-ESP-LR"
HIER = "Hierarchical ESP-LR"
BOOT = 500
N_PERM = 5000
N_SUB = 20
COMPARISONS = [  # (a, b): H0 = a and b have the same test PR-AUC
    (M3, POOLED),
    (M3, "M1 G-ESP (CAEP)"),
    (M3, "B1 Logit-Ratios"),
    ("M1 G-ESP (CAEP)", "B1 Logit-Ratios"),
    ("B2 GBDT-Raw+Lags", "M4 Hybrid (B4+IA-ESP)"),
    ("B2 GBDT-Raw+Lags", "B3 GBDT-IndNorm+Lags"),
    ("B2 GBDT-Raw+Lags", "B4 GBDT-Raw+IndNorm"),
]
PI_GRID = (0.3, 0.5, 0.6, 0.7, 0.8, 0.9)
S_GRID = (0.0, 0.1, 0.25, 0.5, 1.0)
K_GRID = ((40, 0), (40, 20), (40, 40), (80, 40))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _pr(ws, p) -> float:
    return ev.metrics(ws.meta["y"].to_numpy(), p)["PR-AUC"]


# ---------------------------------------------------------------- E10a permutation test
def permutation_test(meta: pd.DataFrame, a: np.ndarray, b: np.ndarray, n_perm: int, seed: int) -> dict:
    y = meta["y"].to_numpy()
    ra, rb = rankdata(a) / len(a), rankdata(b) / len(b)
    obs = average_precision_score(y, ra) - average_precision_score(y, rb)
    _, firm = np.unique(meta["firm_id"].to_numpy(), return_inverse=True)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        swap = rng.random(firm.max() + 1)[firm] < 0.5
        null[i] = average_precision_score(y, np.where(swap, rb, ra)) - average_precision_score(
            y, np.where(swap, ra, rb)
        )
    return dict(
        diff=float(obs),
        p_two_sided=float((1 + (np.abs(null) >= abs(obs) - 1e-12).sum()) / (n_perm + 1)),
        null_q025=float(np.quantile(null, 0.025)),
        null_q975=float(np.quantile(null, 0.975)),
    )


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def permutations(out: Path, main_cfg: Config) -> pd.DataFrame:
    e8 = json.loads((out / "experiments" / "e8_summary.json").read_text(encoding="utf-8"))
    protocols = [
        ("main", main_cfg, None),
        ("strict", dataclasses.replace(main_cfg, **e8["strict_params"]), main_cfg.train_end),
    ]
    recs = []
    for name, cfg, until in protocols:
        d = prepare(cfg, until)
        S, G = windows(d, cfg)
        log(f"E10a {name}: fitting the 9 models")
        preds = fit_predict(d, cfg, S, G)
        meta = S["test"].meta
        rows = []
        for i, (a, b) in enumerate(COMPARISONS):
            r = permutation_test(meta, preds[a], preds[b], N_PERM, cfg.seed + i)
            rows.append(dict(protocol=name, a=a, b=b, **r))
            log(f"    {a.split(' ')[0]} - {b.split(' ')[0]}: {r['diff']:+.3f}, p={r['p_two_sided']:.4f}")
        p_adj = holm(np.array([r["p_two_sided"] for r in rows]))
        for r, q in zip(rows, p_adj, strict=True):
            r["p_holm"] = float(q)
        recs += rows
    return pd.DataFrame(recs)


# ---------------------------------------------------------------- E10b stability selection
def _with_selection(miner: ESPMiner, rows: pd.DataFrame) -> ESPMiner:
    m = copy.copy(miner)
    m.selected = rows.reset_index(drop=True)
    m.pids = sorted(m.selected["pid"].unique())
    m.col_of = {p: i for i, p in enumerate(m.pids)}
    return m


def _stable_rows(full: ESPMiner, freq: dict, fam: str, pi: float) -> pd.DataFrame:
    """ESPs of the full-train miner whose selection frequency over the half-samples is >= pi.
    Per-industry: industry ESPs, plus universal ESPs of stratum ALL (as in M3)."""
    e = full.esps
    if fam == "pooled":
        f = e["pattern"].map(lambda k: freq.get(k, 0) / N_SUB)
    else:
        e = e[(e["stratum"] != "ALL") | (e["type"] == "universal")]
        f = pd.Series([freq.get(k, 0) / N_SUB for k in zip(e["stratum"], e["pattern"], strict=True)], index=e.index)
    return e[f >= pi]


def stability(S, cfg: Config, ia_full: ESPMiner, pool_full: ESPMiner):
    tr, va, te = S["train"], S["valid"], S["test"]
    firms = np.sort(tr.meta["firm_id"].unique())
    freq_ia, freq_pool = {}, {}
    for b in range(N_SUB):
        pick = set(np.random.default_rng(1000 + b).choice(firms, len(firms) // 2, replace=False))
        sub = tr.subset(tr.meta["firm_id"].isin(pick).to_numpy())
        ia = ESPMiner(cfg, True).fit(sub)
        pool = ESPMiner(cfg, False).fit(sub)
        for k in set(zip(ia.selected["stratum"], ia.selected["pattern"], strict=True)):
            freq_ia[k] = freq_ia.get(k, 0) + 1
        for k in set(pool.selected["pattern"]):
            freq_pool[k] = freq_pool.get(k, 0) + 1
        log(f"    E10b half-sample {b + 1}/{N_SUB}: {len(ia.selected)} IA, {len(pool.selected)} pooled selected")

    sel_ia = ia_full.selected.copy()
    sel_ia["freq"] = [freq_ia.get((s, p), 0) / N_SUB for s, p in zip(sel_ia["stratum"], sel_ia["pattern"], strict=True)]
    sel_ia["group"] = np.where(sel_ia["stratum"] == "ALL", "universal (ALL)", sel_ia["type"])
    sel_pool = pool_full.selected.copy()
    sel_pool["freq"] = [freq_pool.get(p, 0) / N_SUB for p in sel_pool["pattern"]]
    sel_pool["group"] = "pooled mining"
    ntr = tr.meta.groupby("industry")["y"].sum()
    sel_ia["train_failures"] = sel_ia["stratum"].map(ntr)
    selected = pd.concat([sel_ia, sel_pool], ignore_index=True)
    summary = (
        selected.groupby("group")["freq"]
        .agg(
            n="size", median="median", mean="mean", ge_60=lambda f: (f >= 0.6).mean(), ge_80=lambda f: (f >= 0.8).mean()
        )
        .reset_index()
    )
    by_ind = (
        sel_ia[sel_ia["stratum"] != "ALL"]
        .groupby("stratum")
        .agg(train_failures=("train_failures", "first"), n=("freq", "size"), median_freq=("freq", "median"))
        .sort_values("train_failures")
        .reset_index()
    )

    # models on stable ESPs only: threshold chosen on validation, test once
    fams = {"pooled": (pool_full, freq_pool), "per-industry": (ia_full, freq_ia)}
    grid, best = [], {}
    for fam, (full, freq) in fams.items():
        for pi in PI_GRID:
            rows = _stable_rows(full, freq, fam, pi)
            if rows.empty:
                continue
            p = ESPLogit(cfg, _with_selection(full, rows)).fit(tr).predict(va)
            grid.append(dict(family=fam, pi=pi, n_features=len(rows), valid_pr_auc=_pr(va, p)))
        g = pd.DataFrame([r for r in grid if r["family"] == fam])
        best[fam] = g.loc[g["valid_pr_auc"].idxmax()]
    grid = pd.DataFrame(grid)

    preds = {
        M3: ESPLogit(cfg, ia_full, M3).fit(tr).predict(te),
        POOLED: ESPLogit(cfg, pool_full, POOLED).fit(tr).predict(te),
    }
    for fam, (full, freq) in fams.items():
        name = f"Stable {fam} ESP-LR"
        rows = _stable_rows(full, freq, fam, float(best[fam]["pi"]))
        preds[name] = ESPLogit(cfg, _with_selection(full, rows), name).fit(tr).predict(te)
    y = te.meta["y"].to_numpy()
    ci, d = ev.bootstrap(te.meta, preds, POOLED, BOOT, cfg.seed)
    test = pd.DataFrame([{"model": k, **ev.metrics(y, p)} for k, p in preds.items()]).merge(
        ci, left_on="model", right_index=True
    )
    test["pi"] = test["model"].map({f"Stable {k} ESP-LR": float(v["pi"]) for k, v in best.items()})
    test["n_features"] = test["model"].map({f"Stable {k} ESP-LR": int(v["n_features"]) for k, v in best.items()})
    return selected, summary, by_ind, grid, test, d[d["metric"] == "PR-AUC"].drop(columns="metric")


# ---------------------------------------------------------------- E10c hierarchical ESP-LR
class HierESPLogit:
    """Shared + per-industry deviation coefficients for each pattern (feature augmentation).

    Shared patterns are the pooled model's top `k_all` ESPs; `k_ind` adds each industry's top
    ESPs from industry-aware mining. With k_ind = 0 and s = 0 the model is Pooled ESP-LR, so the
    validation grid can fall back to it.
    """

    def __init__(self, cfg: Config, pooled: ESPMiner, ia: ESPMiner, k_all: int, k_ind: int, s: float, name: str = HIER):
        self.cfg, self.s, self.name = cfg, s, name
        pats = {pooled.res.patterns[p]: None for p in pooled.esps["pid"].head(k_all)}
        if k_ind:
            e = ia.esps[ia.esps["stratum"] != "ALL"].groupby("stratum", group_keys=False).head(k_ind)
            pats.update({ia.res.patterns[p]: None for p in e["pid"]})
        self.patterns = list(pats)

    def _X(self, ws):
        M = sp.csr_matrix(match(self.patterns, ws.X, self.cfg.max_gap).astype(np.float32))
        ind = ws.meta["industry"].to_numpy()
        D = np.column_stack([(ind == g) for g in self.inds]).astype(np.float32)
        blocks = [M]
        if self.s > 0:
            blocks += [sp.diags(self.s * D[:, j]) @ M for j in range(len(self.inds))]
        blocks.append(sp.csr_matrix(D))
        return sp.hstack(blocks, format="csr")

    def fit(self, ws, panel=None):
        self.inds = sorted(ws.meta["industry"].unique())
        self.lr = LogisticRegression(C=0.3, max_iter=5000).fit(self._X(ws), ws.meta["y"])
        return self

    def predict(self, ws, panel=None):
        return self.lr.predict_proba(self._X(ws))[:, 1]


def hierarchical(S, cfg: Config, ia_full: ESPMiner, pool_full: ESPMiner):
    tr, va, te = S["train"], S["valid"], S["test"]
    grid = []
    for k_all, k_ind in K_GRID:
        for s in S_GRID:
            m = HierESPLogit(cfg, pool_full, ia_full, k_all, k_ind, s).fit(tr)
            grid.append(
                dict(k_all=k_all, k_ind=k_ind, s=s, n_patterns=len(m.patterns), valid_pr_auc=_pr(va, m.predict(va)))
            )
            log(f"    E10c k_all={k_all} k_ind={k_ind} s={s}: valid {grid[-1]['valid_pr_auc']:.3f}")
    grid = pd.DataFrame(grid)
    pooled_valid = _pr(va, ESPLogit(cfg, pool_full, POOLED).fit(tr).predict(va))
    log(f"    (Pooled ESP-LR valid {pooled_valid:.3f}; equals k_all=40, k_ind=0, s=0)")
    best = grid.loc[grid["valid_pr_auc"].idxmax()]
    hier = HierESPLogit(cfg, pool_full, ia_full, int(best.k_all), int(best.k_ind), float(best.s)).fit(tr)
    preds = {
        HIER: hier.predict(te),
        M3: ESPLogit(cfg, ia_full, M3).fit(tr).predict(te),
        POOLED: ESPLogit(cfg, pool_full, POOLED).fit(tr).predict(te),
    }
    y = te.meta["y"].to_numpy()
    ci, d = ev.bootstrap(te.meta, preds, HIER, BOOT, cfg.seed)
    test = pd.DataFrame([{"model": k, **ev.metrics(y, p)} for k, p in preds.items()]).merge(
        ci, left_on="model", right_index=True
    )
    return grid, best, test, d[d["metric"] == "PR-AUC"].drop(columns="metric")


# ---------------------------------------------------------------- driver
def run(out_dir: str | Path = OUT_DIR, parts: str = "psh") -> dict:
    T0 = time.time()
    ctx = load_context(out_dir)
    cfg = ctx["cfg"]
    xo = ctx["out"] / "experiments"
    xo.mkdir(parents=True, exist_ok=True)
    sfile = xo / "e10_summary.json"
    summary = {}

    if "p" in parts:
        perm = permutations(ctx["out"], cfg)
        perm.to_csv(xo / "e10a_permutation.csv", index=False)
        summary["n_perm"] = N_PERM

    if "s" in parts or "h" in parts:
        S, _ = _windows(ctx, cfg)
        log("mining on the full training set (industry-aware and pooled)")
        ia_full = ESPMiner(cfg, True).fit(S["train"])
        pool_full = ESPMiner(cfg, False).fit(S["train"])

    if "s" in parts:
        log(f"E10b stability selection ({N_SUB} half-samples of the training firms)")
        selected, sm, by_ind, grid, test, paired = stability(S, cfg, ia_full, pool_full)
        selected[["group", "stratum", "pattern", "type", "gr", "freq", "train_failures"]].to_csv(
            xo / "e10b_selection_frequency.csv", index=False
        )
        sm.to_csv(xo / "e10b_stability_summary.csv", index=False)
        by_ind.to_csv(xo / "e10b_stability_by_industry.csv", index=False)
        grid.to_csv(xo / "e10b_threshold_selection.csv", index=False)
        test.to_csv(xo / "e10b_test.csv", index=False)
        paired.to_csv(xo / "e10b_paired.csv", index=False)
        summary["n_subsamples"] = N_SUB
        log("\n" + sm.round(3).to_string(index=False))
        log("\n" + test[["model", "PR-AUC", "ap_lo", "ap_hi", "pi", "n_features"]].round(3).to_string(index=False))

    if "h" in parts:
        log("E10c hierarchical ESP-LR (s and pattern set chosen on validation)")
        grid, best, test, paired = hierarchical(S, cfg, ia_full, pool_full)
        grid.to_csv(xo / "e10c_selection.csv", index=False)
        test.to_csv(xo / "e10c_test.csv", index=False)
        paired.to_csv(xo / "e10c_paired.csv", index=False)
        summary["hier_params"] = dict(k_all=int(best.k_all), k_ind=int(best.k_ind), s=float(best.s))
        summary["hier_valid_pr_auc"] = float(best.valid_pr_auc)
        log("\n" + test[["model", "PR-AUC", "ap_lo", "ap_hi"]].round(3).to_string(index=False))

    summary["runtime_min_last"] = (time.time() - T0) / 60
    # merge with what other parts wrote (parts may run as separate processes)
    old = json.loads(sfile.read_text(encoding="utf-8")) if sfile.exists() else {}
    sfile.write_text(json.dumps({**old, **summary}, indent=2), encoding="utf-8")
    log(f"done in {summary['runtime_min_last']:.1f} min -> {xo}")
    return summary
