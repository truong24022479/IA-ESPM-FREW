"""E11  follow-up checks asked for by the review of the report (`iaesp e11`).

  E11a  point differences          every paired comparison of the main protocol reported as the
                                   point difference on the full test set (metric(a) - metric(b)),
                                   with the firm-clustered bootstrap 95% interval of the same
                                   difference.  The report used the bootstrap mean before; the two
                                   differ by up to 0.003.
  E11b  ablation intervals         each ablation variant of M3 against the full model, with a
                                   paired firm-clustered bootstrap interval, so "helps" / "hurts"
                                   can be told apart from noise.
  E11c  more random partitions     E3 with 100 random partitions instead of 10, so that the
                                   one-sided rank p-value can go down to 1/101.
  E11d  wider selection grid       the W x rho grid of the main run stopped at its smallest values
                                   (W = 3, rho = 1.5).  Validation PR-AUC of M3 on a grid that adds
                                   W = 2 and rho = 1.2.  A sensitivity check: the main protocol and
                                   its numbers are not changed after the fact.

Parts: d, a, r, g (default: all).
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluate as ev
from .config import OUT_DIR
from .experiments import _windows, load_context, random_partitions
from .models import ESPLogit, ESPMiner
from .pipeline import collapse_order
from .protocol import POOLED, fit_predict, prepare, windows

M3, M4, M1, B1 = "M3 IA-ESP-LR", "M4 Hybrid (B4+IA-ESP)", "M1 G-ESP (CAEP)", "B1 Logit-Ratios"
BOOT = 500
E3_EXTRA = tuple(range(11, 101))  # E3 used seeds 1..10
GRID_W = (2, 3, 4, 5)
GRID_RHO = (1.2, 1.5, 2.0, 3.0, 5.0)
FULL = "Full IA-ESP-LR"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _pr(y, p) -> float:
    return ev.metrics(y, p)["PR-AUC"]


def rank_p(random_scores, real: float) -> tuple[int, float]:
    """One-sided rank p-value of `real` against a reference set (Phipson & Smyth, 2010):
    (1 + #random >= real) / (N + 1); never 0."""
    r = np.asarray(random_scores, float)
    n_ge = int((r >= real).sum())
    return n_ge, (1 + n_ge) / (len(r) + 1)


def _paired_point(meta: pd.DataFrame, preds: dict, ref: str, seed: int) -> pd.DataFrame:
    """ref - other: point difference on the whole test set + bootstrap interval and mean."""
    y = meta["y"].to_numpy()
    _, d = ev.bootstrap(meta, preds, ref, BOOT, seed)
    d = d[d["metric"] == "PR-AUC"].drop(columns="metric").rename(columns={"mean_diff": "boot_mean"})
    d["point_diff"] = [_pr(y, preds[ref]) - _pr(y, preds[v]) for v in d["versus"]]
    return d[["reference", "versus", "point_diff", "lo", "hi", "boot_mean", "p_one_sided"]]


# ---------------------------------------------------------------- E11a
def point_differences(cfg) -> pd.DataFrame:
    d = prepare(cfg, None)
    S, G = windows(d, cfg)
    log("E11a fitting the 9 models of the main protocol")
    preds = fit_predict(d, cfg, S, G)
    meta = S["test"].meta
    out = [_paired_point(meta, preds, ref, cfg.seed) for ref in (M3, M4, POOLED)]
    extra = _paired_point(meta, {M1: preds[M1], B1: preds[B1]}, M1, cfg.seed)
    tab = pd.concat([*out, extra], ignore_index=True)
    y = meta["y"].to_numpy()
    tab.attrs["pr_auc"] = {k: _pr(y, p) for k, p in preds.items()}
    return tab


# ---------------------------------------------------------------- E11b
def ablation_intervals(ctx, cfg) -> pd.DataFrame:
    S, G = _windows(ctx, cfg)
    tr, te = S["train"], S["test"]
    log("E11b re-fitting the ablation variants")
    full_miner = ESPMiner(cfg, True).fit(tr)
    variants = [
        (FULL, tr, te, dict(industry_aware=True)),
        ("- industry-relative symbols", G["train"], G["test"], dict(industry_aware=True)),
        ("- per-industry mining", tr, te, dict(industry_aware=False)),
        ("- Bayesian shrinkage", tr, te, dict(industry_aware=True, shrink=False)),
        ("- FDR control", tr, te, dict(industry_aware=True, fdr=False)),
        ("- productivity pruning", tr, te, dict(industry_aware=True, productive=False)),
        ("- sequence order (itemsets)", collapse_order(tr), collapse_order(te), dict(industry_aware=True)),
    ]
    preds = {}
    for name, wtr, wte, kw in variants:
        if name == FULL:
            mn = full_miner
        else:
            mn = ESPMiner(cfg, **kw).fit(wtr, res=full_miner.res if kw.get("industry_aware") and wtr is tr else None)
        preds[name] = ESPLogit(cfg, mn, name).fit(wtr).predict(wte)
        log(f"    {name:32s} PR-AUC={_pr(te.meta['y'].to_numpy(), preds[name]):.4f}")
    tab = _paired_point(te.meta, preds, FULL, cfg.seed)
    # report as variant - full (positive = removing the component helps)
    tab = tab.assign(
        variant=tab["versus"],
        diff=-tab["point_diff"],
        lo_v=-tab["hi"],
        hi_v=-tab["lo"],
    )[["variant", "diff", "lo_v", "hi_v"]].rename(columns={"lo_v": "lo", "hi_v": "hi"})
    y = te.meta["y"].to_numpy()
    tab.insert(1, "pr_auc", [_pr(y, preds[v]) for v in tab["variant"]])
    tab["significant"] = (tab["lo"] > 0) | (tab["hi"] < 0)
    return tab


# ---------------------------------------------------------------- E11c
def more_partitions(ctx, cfg, xo: Path) -> tuple[pd.DataFrame, dict]:
    S, _ = _windows(ctx, cfg)
    old = pd.read_csv(xo / "e3_random_partitions.csv")
    real = float(old.loc[old["partition"] == "real industries", "pr_auc"].iloc[0])
    pooled = float(old.loc[old["partition"].str.startswith("none"), "pr_auc"].iloc[0])
    log(f"E11c {len(E3_EXTRA)} more random partitions (E3 had seeds 1-10)")
    new = random_partitions(S, cfg, real, pooled, seeds=E3_EXTRA)
    new = new[new["partition"].str.startswith("random")]
    allp = pd.concat([old, new], ignore_index=True)
    r = allp.loc[allp["partition"].str.startswith("random"), "pr_auc"].to_numpy()
    n_ge, p_rank = rank_p(r, real)
    summ = dict(
        n_partitions=len(r),
        random_mean=float(r.mean()),
        random_sd=float(r.std(ddof=1)),
        random_min=float(r.min()),
        random_max=float(r.max()),
        random_q025=float(np.quantile(r, 0.025)),
        random_q975=float(np.quantile(r, 0.975)),
        real=real,
        pooled=pooled,
        n_random_ge_real=n_ge,
        rank_p_one_sided=p_rank,
        n_random_ge_pooled=int((r >= pooled).sum()),
    )
    return allp, summ


# ---------------------------------------------------------------- E11d
def wider_grid(ctx, cfg, out: Path) -> pd.DataFrame:
    old = pd.read_csv(out / "selection_w_rho.csv")
    done = {(int(r.window), float(r.min_gr)): float(r["PR-AUC"]) for _, r in old.iterrows()}
    recs = []
    for W in GRID_W:
        cw = dataclasses.replace(cfg, window=W)
        todo = [rho for rho in GRID_RHO if (W, rho) not in done]
        for rho in GRID_RHO:
            if (W, rho) in done:
                recs.append(dict(window=W, min_gr=rho, valid_pr_auc=done[(W, rho)], source="main run"))
        if not todo:
            continue
        S, _ = _windows(ctx, cw)
        res = None
        for rho in todo:
            c = dataclasses.replace(cw, min_gr=rho)
            mn = ESPMiner(c, True).fit(S["train"], res=res)
            res = mn.res
            p = ESPLogit(c, mn).fit(S["train"]).predict(S["valid"])
            recs.append(dict(window=W, min_gr=rho, valid_pr_auc=_pr(S["valid"].meta["y"].to_numpy(), p), source="E11d"))
            log(f"    W={W} rho={rho:g}: valid PR-AUC={recs[-1]['valid_pr_auc']:.4f}")
    return pd.DataFrame(recs).sort_values(["window", "min_gr"]).reset_index(drop=True)


def run(out_dir: str | Path = OUT_DIR, parts: str = "dagr") -> dict:
    T0 = time.time()
    ctx = load_context(out_dir)
    cfg = ctx["cfg"]
    xo = ctx["out"] / "experiments"
    xo.mkdir(parents=True, exist_ok=True)
    sfile = xo / "e11_summary.json"
    summary = json.loads(sfile.read_text(encoding="utf-8")) if sfile.exists() else {}

    def save():
        summary["runtime_min_last"] = (time.time() - T0) / 60
        sfile.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if "d" in parts:
        tab = point_differences(cfg)
        tab.to_csv(xo / "e11a_point_differences.csv", index=False)
        summary["test_pr_auc"] = tab.attrs["pr_auc"]
        log("\n" + tab.round(4).to_string(index=False))
        save()
    if "a" in parts:
        tab = ablation_intervals(ctx, cfg)
        tab.to_csv(xo / "e11b_ablation_intervals.csv", index=False)
        log("\n" + tab.round(4).to_string(index=False))
        save()
    if "g" in parts:
        log("E11d wider W x rho grid (validation PR-AUC of M3)")
        g = wider_grid(ctx, cfg, ctx["out"])
        g.to_csv(xo / "e11d_wider_grid.csv", index=False)
        best = g.loc[g["valid_pr_auc"].idxmax()]
        summary["wider_grid_best"] = dict(
            window=int(best.window), min_gr=float(best.min_gr), valid_pr_auc=float(best.valid_pr_auc)
        )
        log("\n" + g.round(4).to_string(index=False))
        save()
    if "r" in parts:
        allp, summ = more_partitions(ctx, cfg, xo)
        allp.to_csv(xo / "e11c_random_partitions.csv", index=False)
        summary["e3_100"] = summ
        log(json.dumps(summ, indent=2))
        save()
    log(f"done in {(time.time() - T0) / 60:.1f} min -> {xo}")
    return summary
