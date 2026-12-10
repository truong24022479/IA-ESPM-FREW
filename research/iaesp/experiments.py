"""Follow-up experiments run after the main study (`iaesp experiments`).

The main run found that industry-aware mining (M3) is *worse* than mining all industries
together.  These experiments test why, and whether a principled variant fixes it.  All
hyper-parameters of the main run are reused; anything new is chosen on validation only.

  E1  per-industry diagnosis      where does per-industry mining lose, and does the loss
                                  shrink with the number of training failures?
  E2  pattern replication         do ESPs mined on train still emerge on the test years?
                                  (industry-specific vs shared/universal vs pooled)
  E3  random-partition test       split firms into random "industries" of the same sizes:
                                  is the loss due to industry information or to fragmentation?
                                  (10 random partitions)
  E4  learning curve              per-industry vs pooled mining as training data grows
                                  (10 firm subsamples per fraction, t-intervals of the gap)
  E5  hierarchical back-off       pooled ESPs + industry ESPs only for industries with
                                  >= tau training failures (tau, k chosen on validation)
  E6  robustness                  horizon h = 1 and an earlier train/valid/test split
"""

from __future__ import annotations

import copy
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import data_io, plots
from . import evaluate as ev
from . import symbolize as sy
from .config import OUT_DIR, Config
from .contrast import bh_fdr
from .miner import match
from .models import GBDT, CAEPModel, ESPLogit, ESPMiner, LogitRatios
from .pipeline import split_windows
from .sequences import Windows

M3, GLR, HB = "M3 IA-ESP-LR", "Pooled ESP-LR", "HB-ESP-LR"
BOOT = 500
E3_SEEDS = tuple(range(1, 11))
E4_SEEDS = tuple(range(10))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- setup
def load_context(out_dir: str | Path) -> dict:
    out = Path(out_dir)
    saved = json.loads((out / "results.json").read_text(encoding="utf-8"))["config"]
    fields = {f.name for f in dataclasses.fields(Config)}
    cfg = Config(**{k: v for k, v in saved.items() if k in fields})
    panel = data_io.load(cfg)
    panel = sy.add_changes(sy.winsorize(panel, cfg), cfg)
    panel = pd.concat([panel, sy.industry_relative_z(panel, cfg)], axis=1).reset_index(drop=True)
    items_ia, vocab = sy.symbolize(panel, cfg, "industry")
    items_gl, _ = sy.symbolize(panel, cfg, "global")
    return dict(out=out, cfg=cfg, panel=panel, items_ia=items_ia, items_gl=items_gl, vocab=vocab)


def _windows(ctx, cfg):
    _, S = split_windows(ctx["panel"], ctx["items_ia"], ctx["vocab"], cfg)
    _, G = split_windows(ctx["panel"], ctx["items_gl"], ctx["vocab"], cfg)
    return S, G


def _relabel(ws: Windows, labels: np.ndarray) -> Windows:
    return Windows(ws.meta.assign(industry=labels), ws.X, ws.rows, ws.vocab)


def reselect(miner: ESPMiner, k_all: int, k_ind: int, strata: list[str]) -> ESPMiner:
    """Copy of a fitted industry-aware miner whose feature set = top k_all pooled ESPs
    (stratum ALL, any type) + top k_ind ESPs of each industry in `strata`."""
    m = copy.copy(miner)
    e = miner.esps
    parts = [e[e["stratum"] == "ALL"].head(k_all)]
    if strata and k_ind > 0:
        parts.append(e[e["stratum"].isin(strata)].groupby("stratum", group_keys=False).head(k_ind))
    m.selected = pd.concat(parts).reset_index(drop=True)
    m.pids = sorted(m.selected["pid"].unique())
    m.col_of = {p: i for i, p in enumerate(m.pids)}
    return m


def _pr(ws, p):
    return ev.metrics(ws.meta["y"].to_numpy(), p)["PR-AUC"]


def _paired(meta, preds, ref, n_boot, seed):
    _, d = ev.bootstrap(meta, preds, ref, n_boot, seed)
    return d[d["metric"] == "PR-AUC"].drop(columns="metric")


# ---------------------------------------------------------------- E1 per-industry
def per_industry(S, panel, ia_miner, pooled_miner, cfg) -> pd.DataFrame:
    tr, te = S["train"], S["test"]
    p_ia = ESPLogit(cfg, ia_miner, M3).fit(tr).predict(te)
    p_pool = ESPLogit(cfg, pooled_miner, GLR).fit(tr).predict(te)
    p_b2 = GBDT(cfg, "raw").fit(tr, panel).predict(te, panel)
    recs = []
    ntr = tr.meta.groupby("industry")["y"].sum()
    for g, idx in te.meta.groupby("industry").groups.items():
        idx = np.asarray(idx)
        sub = te.meta.loc[idx].reset_index(drop=True)
        y = sub["y"].to_numpy()
        if y.sum() < 3:
            continue
        preds = {M3: p_ia[idx], GLR: p_pool[idx]}
        d = _paired(sub, preds, M3, BOOT, cfg.seed).iloc[0]
        recs.append(
            dict(
                industry=g,
                train_failures=int(ntr.get(g, 0)),
                test_windows=len(y),
                test_failures=int(y.sum()),
                pr_auc_industry_aware=ev.metrics(y, p_ia[idx])["PR-AUC"],
                pr_auc_pooled=ev.metrics(y, p_pool[idx])["PR-AUC"],
                pr_auc_b2=ev.metrics(y, p_b2[idx])["PR-AUC"],
                diff=d["mean_diff"],
                lo=d["lo"],
                hi=d["hi"],
            )
        )
    df = pd.DataFrame(recs).sort_values("train_failures").reset_index(drop=True)
    rho, p = stats.spearmanr(df["train_failures"], df["diff"])
    df.attrs["spearman"] = (float(rho), float(p))
    return df


# ---------------------------------------------------------------- E2 replication
def replication(miner: ESPMiner, test: Windows, cfg, family: str) -> pd.DataFrame:
    """Hold-out support of every ESP of `miner` in its own stratum on the test windows."""
    e = miner.esps.copy()
    pids = sorted(e["pid"].unique())
    col = {p: i for i, p in enumerate(pids)}
    M = match([miner.res.patterns[p] for p in pids], test.X, cfg.max_gap)
    y = test.meta["y"].to_numpy() == 1
    ind = test.meta["industry"].to_numpy()
    c1, n1, c0, n0 = [], [], [], []
    for r in e.itertuples():
        inside = np.ones(len(y), bool) if r.stratum == "ALL" else (ind == r.stratum)
        hit = M[:, col[r.pid]] & inside
        c1.append(int((hit & y).sum()))
        n1.append(int((inside & y).sum()))
        c0.append(int((hit & ~y).sum()))
        n0.append(int((inside & ~y).sum()))
    e["c1"], e["n1"], e["c0"], e["n0"] = c1, n1, c0, n0
    e = e[e["n1"] > 0].copy()
    e["gr_test"] = ((e.c1 + 0.5) / (e.n1 + 1)) / ((e.c0 + 0.5) / (e.n0 + 1))
    e["p_test"] = stats.hypergeom.sf(e.c1 - 1, e.n1 + e.n0, e.c1 + e.c0, e.n1)
    e["q_test"] = bh_fdr(e["p_test"].to_numpy()[:, None])[:, 0]
    e["family"] = family
    e["group"] = np.where(e["stratum"] == "ALL", "pooled (ALL)", e["type"])
    return e


def replication_summary(rep: pd.DataFrame, top_k: int, rho: float) -> pd.DataFrame:
    rep = rep.copy()
    rep["rank"] = rep.groupby(["family", "stratum"]).cumcount()
    rows = []
    for scope, d0 in (("all ESPs", rep), (f"top-{top_k} per stratum", rep[rep["rank"] < top_k])):
        for (fam, grp), d in d0.groupby(["family", "group"]):
            rows.append(
                dict(
                    scope=scope,
                    family=fam,
                    group=grp,
                    n_esps=len(d),
                    median_test_failures=float(d["n1"].median()),
                    direction_replicates=float((d["gr_test"] > 1).mean()),
                    gr_test_ge_rho=float((d["gr_test"] >= rho).mean()),
                    significant_q05=float((d["q_test"] < 0.05).mean()),
                    median_gr_train=float(d["gr"].median()),
                    median_gr_test=float(d["gr_test"].median()),
                    median_shrink=float((np.log(d["gr_test"]) / np.log(d["gr"])).median()),
                )
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- E3 random partitions
def random_partitions(S, cfg, ia_pr: float, pooled_pr: float, seeds=E3_SEEDS) -> pd.DataFrame:
    tr, te = S["train"], S["test"]
    firms = pd.concat([tr.meta, S["valid"].meta, te.meta])[["firm_id", "industry"]].drop_duplicates("firm_id")
    sizes = firms["industry"].value_counts()
    recs = [
        dict(partition="real industries", seed=None, pr_auc=ia_pr),
        dict(partition="none (pooled)", seed=None, pr_auc=pooled_pr),
    ]
    for s in seeds:
        rng = np.random.default_rng(s)
        labels = np.repeat([f"G{i:02d}" for i in range(len(sizes))], sizes.to_numpy())
        rng.shuffle(labels)
        lab = dict(zip(firms["firm_id"], labels, strict=True))
        rtr, rte = (
            _relabel(tr, tr.meta["firm_id"].map(lab).to_numpy()),
            _relabel(te, te.meta["firm_id"].map(lab).to_numpy()),
        )
        mn = ESPMiner(cfg, True).fit(rtr)
        p = ESPLogit(cfg, mn, "random").fit(rtr).predict(rte)
        recs.append(dict(partition="random, same sizes", seed=s, pr_auc=_pr(rte, p)))
        log(f"    E3 random partition seed {s}: PR-AUC={recs[-1]['pr_auc']:.3f}")
    return pd.DataFrame(recs)


# ---------------------------------------------------------------- E4 learning curve
def learning_curve(S, cfg, fracs=(0.25, 0.5, 0.75), seeds=E4_SEEDS, full=None) -> pd.DataFrame:
    tr, te = S["train"], S["test"]
    firms = tr.meta["firm_id"].unique()
    recs = [] if full is None else [dict(frac=1.0, seed=0, **full)]
    for f in fracs:
        for s in seeds:
            pick = set(np.random.default_rng(100 + s).choice(firms, int(f * len(firms)), replace=False))
            sub = tr.subset(tr.meta["firm_id"].isin(pick).to_numpy())
            out = {"train_failures": int(sub.meta["y"].sum())}
            for name, ia in ((M3, True), (GLR, False)):
                mn = ESPMiner(cfg, ia).fit(sub)
                out[name] = _pr(te, ESPLogit(cfg, mn, name).fit(sub).predict(te))
            recs.append(dict(frac=f, seed=s, **out))
            log(f"    E4 frac={f} seed={s}: IA={out[M3]:.3f} pooled={out[GLR]:.3f}")
    return pd.DataFrame(recs)


def _t_ci(x: np.ndarray) -> tuple[float | None, float | None]:
    x = np.asarray(x, float)
    if len(x) < 2:  # a single run (the full training set) has no interval; None keeps the JSON valid
        return None, None
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean() - h), float(x.mean() + h)


def e3_summary(e3: pd.DataFrame) -> dict:
    r = e3.loc[e3["partition"].str.startswith("random"), "pr_auc"].to_numpy()
    real = float(e3.loc[e3["partition"] == "real industries", "pr_auc"].iloc[0])
    pooled = float(e3.loc[e3["partition"].str.startswith("none"), "pr_auc"].iloc[0])
    lo, hi = _t_ci(r)
    return dict(
        n_seeds=len(r),
        random_mean=float(r.mean()),
        random_sd=float(r.std(ddof=1)),
        random_min=float(r.min()),
        random_max=float(r.max()),
        random_mean_ci=(lo, hi),
        real=real,
        pooled=pooled,
        real_minus_random=real - float(r.mean()),
        share_random_ge_real=float((r >= real).mean()),
        share_random_ge_pooled=float((r >= pooled).mean()),
    )


def e4_summary(e4: pd.DataFrame) -> list[dict]:
    rows = []
    for f, d in e4.groupby("frac"):
        gap = (d[M3] - d[GLR]).to_numpy()
        lo, hi = _t_ci(gap)
        rows.append(
            dict(
                frac=float(f),
                n=len(d),
                train_failures=float(d["train_failures"].mean()),
                ia_mean=float(d[M3].mean()),
                pooled_mean=float(d[GLR].mean()),
                gap_mean=float(gap.mean()),
                gap_lo=lo,
                gap_hi=hi,
                share_ia_wins=float((gap > 0).mean()),
            )
        )
    return rows


# ---------------------------------------------------------------- E5 hierarchical back-off
def hierarchical(S, ia_miner, cfg, taus=(None, 150, 100, 60, 0), k_alls=(20, 40, 80, 150), k_inds=(10, 20, 40)):
    tr, va = S["train"], S["valid"]
    ntr = tr.meta.groupby("industry")["y"].sum()
    grid = []
    for tau in taus:
        strata = [] if tau is None else sorted(ntr[ntr >= tau].index)
        for ka in k_alls:
            for ki in k_inds if strata else (0,):
                m = reselect(ia_miner, ka, ki, strata)
                p = ESPLogit(cfg, m, HB).fit(tr).predict(va)
                grid.append(
                    dict(
                        tau="none (pooled only)" if tau is None else tau,
                        k_all=ka,
                        k_ind=ki,
                        n_industries=len(strata),
                        n_features=len(m.selected),
                        valid_pr_auc=_pr(va, p),
                    )
                )
    grid = pd.DataFrame(grid)
    best = grid.loc[grid["valid_pr_auc"].idxmax()]
    tau = None if best["tau"] == "none (pooled only)" else int(best["tau"])
    strata = [] if tau is None else sorted(ntr[ntr >= tau].index)
    model = ESPLogit(cfg, reselect(ia_miner, int(best["k_all"]), int(best["k_ind"]), strata), HB).fit(tr)
    return grid, best, model


# ---------------------------------------------------------------- E6 robustness
def robustness(ctx, base_cfg, hb_params) -> pd.DataFrame:
    variants = [
        ("main: h=2, test 2014-2017", {}),
        ("h=1 (next-year filing)", {"horizon": 1}),
        ("earlier split: train<=2007, valid 2008-2010, test 2011-2017", {"train_end": 2007, "valid_end": 2010}),
    ]
    recs = []
    for name, kw in variants:
        cfg = dataclasses.replace(base_cfg, **kw)
        S, G = _windows(ctx, cfg)
        tr, te = S["train"], S["test"]
        panel = ctx["panel"]
        ia = ESPMiner(cfg, True).fit(tr)
        pool = ESPMiner(cfg, False).fit(tr)
        ntr = tr.meta.groupby("industry")["y"].sum()
        tau = hb_params["tau"]
        strata = [] if tau is None else sorted(ntr[ntr >= tau].index)
        preds = {
            "B1 Logit-Ratios": LogitRatios(cfg).fit(tr, panel).predict(te, panel),
            "B2 GBDT-Raw+Lags": GBDT(cfg, "raw").fit(tr, panel).predict(te, panel),
            "M1 G-ESP (CAEP)": CAEPModel(cfg, industry_aware=False).fit(G["train"]).predict(G["test"]),
            M3: ESPLogit(cfg, ia, M3).fit(tr).predict(te),
            GLR: ESPLogit(cfg, pool, GLR).fit(tr).predict(te),
            HB: ESPLogit(cfg, reselect(ia, hb_params["k_all"], hb_params["k_ind"], strata), HB).fit(tr).predict(te),
        }
        y = te.meta["y"].to_numpy()
        d = _paired(te.meta, {M3: preds[M3], GLR: preds[GLR], HB: preds[HB]}, GLR, BOOT, cfg.seed)
        row = dict(variant=name, test_windows=len(y), test_failures=int(y.sum()))
        row.update({k: ev.metrics(y, p)["PR-AUC"] for k, p in preds.items()})
        for r in d.itertuples():
            row[f"{r.versus} - pooled"] = f"{-r.mean_diff:+.3f} [{-r.hi:+.3f}, {-r.lo:+.3f}]"
        recs.append(row)
        log(f"    E6 {name}: " + ", ".join(f"{k.split(' ')[0]}={row[k]:.3f}" for k in preds))
    return pd.DataFrame(recs)


# ---------------------------------------------------------------- driver
def run(out_dir: str | Path = OUT_DIR) -> dict:
    T0 = time.time()
    ctx = load_context(out_dir)
    cfg = ctx["cfg"]
    xo = ctx["out"] / "experiments"
    xo.mkdir(parents=True, exist_ok=True)
    log(f"setup: W={cfg.window} rho={cfg.min_gr:g} top_k={cfg.top_k} h={cfg.horizon}")
    S, G = _windows(ctx, cfg)
    panel = ctx["panel"]
    tr, te = S["train"], S["test"]

    log("mining: industry-aware, pooled (same symbols), pooled with global symbols")
    ia = ESPMiner(cfg, True).fit(tr)
    pool = ESPMiner(cfg, False).fit(tr)
    glob = ESPMiner(cfg, False).fit(G["train"])

    log("E1 per-industry diagnosis")
    e1 = per_industry(S, panel, ia, pool, cfg)
    e1.to_csv(xo / "e1_per_industry.csv", index=False)

    log("E2 pattern replication on the test years")
    rep = pd.concat(
        [
            replication(ia, te, cfg, "industry-aware mining"),
            replication(glob, G["test"], cfg, "pooled mining, global symbols"),
        ],
        ignore_index=True,
    )
    rep.to_csv(xo / "e2_replication_all.csv.gz", index=False)
    e2 = replication_summary(rep, cfg.top_k, cfg.min_gr)
    e2.to_csv(xo / "e2_replication_summary.csv", index=False)

    p_ia, p_pool = ESPLogit(cfg, ia, M3).fit(tr).predict(te), ESPLogit(cfg, pool, GLR).fit(tr).predict(te)
    ia_pr, pool_pr = _pr(te, p_ia), _pr(te, p_pool)

    log("E3 random-partition test")
    e3 = random_partitions(S, cfg, ia_pr, pool_pr)
    e3.to_csv(xo / "e3_random_partitions.csv", index=False)

    log("E4 learning curve")
    e4 = learning_curve(S, cfg, full={"train_failures": int(tr.meta["y"].sum()), M3: ia_pr, GLR: pool_pr})
    e4.to_csv(xo / "e4_learning_curve.csv", index=False)

    log("E5 hierarchical back-off (selection on validation, test once)")
    grid, best, hb = hierarchical(S, ia, cfg)
    grid.to_csv(xo / "e5_hb_selection.csv", index=False)
    p_hb = hb.predict(te)
    b2 = GBDT(cfg, "raw").fit(tr, panel).predict(te, panel)
    preds = {HB: p_hb, M3: p_ia, GLR: p_pool, "B2 GBDT-Raw+Lags": b2}
    y = te.meta["y"].to_numpy()
    ci, d = ev.bootstrap(te.meta, preds, HB, BOOT, cfg.seed)
    e5 = pd.DataFrame([{"model": k, **ev.metrics(y, p)} for k, p in preds.items()]).merge(
        ci, left_on="model", right_index=True
    )
    e5.to_csv(xo / "e5_hb_test.csv", index=False)
    d.to_csv(xo / "e5_hb_paired.csv", index=False)
    hb_coef = hb.coefficients()
    hb_coef.to_csv(xo / "e5_hb_coefficients.csv", index=False)
    tau = None if best["tau"] == "none (pooled only)" else int(best["tau"])
    hb_params = dict(tau=tau, k_all=int(best["k_all"]), k_ind=int(best["k_ind"]))
    log(f"    chosen {hb_params}, test PR-AUC={_pr(te, p_hb):.3f}")

    log("E6 robustness")
    e6 = robustness(ctx, cfg, hb_params)
    e6.to_csv(xo / "e6_robustness.csv", index=False)

    log("figures")
    figs = ctx["out"] / "figures"
    plots.per_industry(e1, figs / "11_per_industry.png")
    plots.replication(e2[e2["scope"].str.startswith("top")], figs / "12_replication.png")
    plots.learning_curve(e4, figs / "13_learning_curve.png", M3, GLR)
    plots.partitions(e3, figs / "14_random_partitions.png")

    summary = dict(
        e1_spearman=e1.attrs["spearman"],
        e3=e3_summary(e3),
        e4=e4_summary(e4),
        hb_params=hb_params,
        hb_valid_pr_auc=float(best["valid_pr_auc"]),
        runtime_min=(time.time() - T0) / 60,
    )
    (xo / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"done in {summary['runtime_min']:.1f} min -> {xo}")
    return summary
