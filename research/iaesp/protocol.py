"""E8  stricter evaluation protocol + firms never seen in training (`iaesp e8`).

The main run splits windows by observation year t.  Two details of that protocol are
checked here, without changing the main run:

  * winsorization bounds came from all years; here they come from the training years only;
  * with horizon h = 2, labels of the last training years fall in the validation years and
    labels of the last validation years fall in the test years.  This matters for model
    selection: a choice made "at the end of valid_end" may only use outcomes known by then.
    Purging for selection keeps train windows with t + h <= train_end and validation windows
    with t + h <= valid_end.  The final models need no purging: they are fitted on train
    (labels end at train_end + h, before the first test year), as in the main run.

Variants, each scored on the same test windows (t > valid_end):

  main           main protocol, main hyper-parameters (must reproduce metrics_test.csv)
  winsor-train   winsorization bounds from the training years, main hyper-parameters
  strict         winsor-train + W / rho / top_k re-chosen with purged train/valid windows
  purged-train   winsor-train, main hyper-parameters, final models fitted on purged train
                 (a control: shows the cost of throwing away the last training years)

E8b scores every model of the main variant separately on test firms that have a training
window and on firms that do not (new firms), with firm-clustered bootstrap CIs.

E8c refits the gradient-boosting models (B2, B3, B4, M4) of the main variant with 10 seeds.
HistGradientBoosting holds out a random 10% of the training rows for early stopping, so its
test PR-AUC depends on the seed; the pattern models (logistic / CAEP) are deterministic.

Parts: "a" = variants + E8b, "c" = E8c.
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data_io
from . import evaluate as ev
from . import symbolize as sy
from .config import OUT_DIR, Config
from .models import GBDT, CAEPModel, ESPLogit, ESPMiner, Hybrid, LogitRatios
from .pipeline import GRID_RHO, GRID_TOPK, GRID_W, REF_M3, split_windows

POOLED = "Pooled ESP-LR"
BOOT = 500
SEEDS = range(10)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def prepare(cfg: Config, until: int | None) -> dict:
    panel = data_io.load(cfg)
    panel = sy.add_changes(sy.winsorize(panel, cfg, until), cfg)
    panel = pd.concat([panel, sy.industry_relative_z(panel, cfg)], axis=1).reset_index(drop=True)
    items_ia, vocab = sy.symbolize(panel, cfg, "industry")
    items_gl, _ = sy.symbolize(panel, cfg, "global")
    return dict(panel=panel, items_ia=items_ia, items_gl=items_gl, vocab=vocab)


def windows(d: dict, cfg: Config, purge: tuple[str, ...] = ()):
    """purge: splits ("train", "valid") whose windows must have their label observed by the
    end of the split (t + horizon <= split end)."""
    _, S = split_windows(d["panel"], d["items_ia"], d["vocab"], cfg)
    _, G = split_windows(d["panel"], d["items_gl"], d["vocab"], cfg)
    ends = {"train": cfg.train_end, "valid": cfg.valid_end}
    for W in (S, G):
        for split in purge:
            W[split] = W[split].subset((W[split].meta["t"] + cfg.horizon <= ends[split]).to_numpy())
    return S, G


SELECTION_PURGE = ("train", "valid")


def select(d: dict, cfg: Config, purge: tuple[str, ...]) -> tuple[Config, pd.DataFrame]:
    """W x rho, then top_k, by validation PR-AUC of IA-ESP-LR (as in the main run)."""
    recs = []
    for W in GRID_W:
        cw = dataclasses.replace(cfg, window=W)
        S, _ = windows(d, cw, purge)
        res = None
        for rho in GRID_RHO:
            c = dataclasses.replace(cw, min_gr=rho)
            mn = ESPMiner(c, True).fit(S["train"], res=res)
            res = mn.res
            p = ESPLogit(c, mn).fit(S["train"]).predict(S["valid"])
            recs.append(dict(step="W x rho", window=W, min_gr=rho, top_k=cfg.top_k, valid_pr_auc=_pr(S["valid"], p)))
    g = pd.DataFrame(recs)
    cfg = dataclasses.replace(cfg, **_best_w_rho(g))
    S, _ = windows(d, cfg, purge)
    res = None
    for k in GRID_TOPK:
        ck = dataclasses.replace(cfg, top_k=k)
        mn = ESPMiner(ck, True).fit(S["train"], res=res)
        res = mn.res
        p = ESPLogit(ck, mn).fit(S["train"]).predict(S["valid"])
        recs.append(dict(step="top_k", window=cfg.window, min_gr=cfg.min_gr, top_k=k, valid_pr_auc=_pr(S["valid"], p)))
    g = pd.DataFrame(recs)
    return dataclasses.replace(cfg, **_best_top_k(g)), g


def _best_w_rho(g: pd.DataFrame) -> dict:
    w = g[g["step"] == "W x rho"]
    best = w.loc[w["valid_pr_auc"].idxmax()]
    return dict(window=int(best.window), min_gr=float(best.min_gr))


def _best_top_k(g: pd.DataFrame) -> dict:
    t = g[g["step"] == "top_k"]
    return dict(top_k=int(t.loc[t["valid_pr_auc"].idxmax(), "top_k"]))


def _pr(ws, p) -> float:
    return ev.metrics(ws.meta["y"].to_numpy(), p)["PR-AUC"]


def fit_predict(d: dict, cfg: Config, S, G) -> dict[str, np.ndarray]:
    """The eight models of the main run plus pooled ESP-LR, fitted on train, scored on test."""
    panel, tr = d["panel"], S["train"]
    m2 = CAEPModel(cfg, industry_aware=True).fit(tr)
    miner = m2.miner
    models = [
        (LogitRatios(cfg).fit(tr, panel), S),
        (GBDT(cfg, "raw").fit(tr, panel), S),
        (GBDT(cfg, "norm").fit(tr, panel), S),
        (GBDT(cfg, "both").fit(tr, panel), S),
        (CAEPModel(cfg, industry_aware=False).fit(G["train"]), G),
        (m2, S),
        (ESPLogit(cfg, miner).fit(tr), S),
        (Hybrid(cfg, miner).fit(tr, panel), S),
        (ESPLogit(cfg, ESPMiner(cfg, False).fit(tr), POOLED).fit(tr), S),
    ]
    return {m.name: m.predict(W["test"], panel) for m, W in models}


def score(meta: pd.DataFrame, preds: dict, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = meta["y"].to_numpy()
    ci, diffs = ev.bootstrap(meta, preds, REF_M3, BOOT, seed)
    tab = pd.DataFrame([{"model": k, **ev.metrics(y, p)} for k, p in preds.items()])
    tab = tab.merge(ci, left_on="model", right_index=True)
    return tab, diffs[diffs["metric"] == "PR-AUC"].drop(columns="metric")


def seed_sensitivity(d: dict, cfg: Config) -> pd.DataFrame:
    S, _ = windows(d, cfg)
    tr, te, panel = S["train"], S["test"], d["panel"]
    y = te.meta["y"].to_numpy()
    miner = ESPMiner(cfg, True).fit(tr)
    recs = []
    for seed in SEEDS:
        c = dataclasses.replace(cfg, seed=seed)
        for m in (GBDT(c, "raw"), GBDT(c, "norm"), GBDT(c, "both"), Hybrid(c, miner)):
            recs.append(dict(model=m.name, seed=seed, **ev.metrics(y, m.fit(tr, panel).predict(te, panel))))
        log(f"    seed {seed}: " + ", ".join(f"{r['model'].split(' ')[0]}={r['PR-AUC']:.3f}" for r in recs[-4:]))
    return pd.DataFrame(recs)


def run(out_dir: str | Path = OUT_DIR, fresh: bool = False, parts: str = "ac") -> dict:
    """fresh=False reuses a saved e8_selection.csv (the slow part: one mining per W)."""
    T0 = time.time()
    out = Path(out_dir)
    xo = out / "experiments"
    xo.mkdir(parents=True, exist_ok=True)
    saved = json.loads((out / "results.json").read_text(encoding="utf-8"))["config"]
    fields = {f.name for f in dataclasses.fields(Config)}
    main_cfg = Config(**{k: v for k, v in saved.items() if k in fields})
    sfile = xo / "e8_summary.json"
    summary = json.loads(sfile.read_text(encoding="utf-8")) if sfile.exists() else {}

    loose = prepare(main_cfg, None)
    if "c" in parts:
        log("E8c gradient-boosting models with 10 seeds (main protocol)")
        seeds = seed_sensitivity(loose, main_cfg)
        seeds.to_csv(xo / "e8_seeds.csv", index=False)
        agg = seeds.groupby("model")["PR-AUC"].agg(["mean", "std", "min", "max"])
        summary["seeds"] = {m: {k: float(v) for k, v in r.items()} for m, r in agg.iterrows()}
        log("\n" + agg.round(3).to_string())
    if "a" not in parts:
        sfile.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    strict = prepare(main_cfg, main_cfg.train_end)
    sel_file = xo / "e8_selection.csv"
    if sel_file.exists() and not fresh:
        grid = pd.read_csv(sel_file)
        strict_cfg = dataclasses.replace(main_cfg, **_best_w_rho(grid), **_best_top_k(grid))
        log(f"E8 strict protocol: reusing {sel_file.name}")
    else:
        log("E8 strict protocol: re-choosing W, rho, top_k on the purged train/validation windows")
        strict_cfg, grid = select(strict, main_cfg, SELECTION_PURGE)
        grid.to_csv(sel_file, index=False)
    log(f"    chosen W={strict_cfg.window} rho={strict_cfg.min_gr:g} top_k={strict_cfg.top_k}")

    variants = [
        ("main", loose, main_cfg, ()),
        ("winsor-train", strict, main_cfg, ()),
        ("strict", strict, strict_cfg, ()),
        ("purged-train", strict, main_cfg, ("train",)),
    ]
    tabs, diffs, info, kept = [], [], [], {}
    for name, d, cfg, purge in variants:
        S, G = windows(d, cfg, purge)
        preds = fit_predict(d, cfg, S, G)
        tab, dif = score(S["test"].meta, preds, cfg.seed)
        tabs.append(tab.assign(variant=name))
        diffs.append(dif.assign(variant=name))
        tr, va = S["train"].meta, S["valid"].meta
        info.append(
            dict(
                variant=name,
                window=cfg.window,
                min_gr=cfg.min_gr,
                top_k=cfg.top_k,
                train_windows=len(tr),
                train_failures=int(tr["y"].sum()),
                valid_windows=len(va),
                valid_failures=int(va["y"].sum()),
                test_windows=len(S["test"].meta),
                test_failures=int(S["test"].meta["y"].sum()),
            )
        )
        kept[name] = (S, preds, cfg)
        pr = zip(tab["model"], tab["PR-AUC"], strict=True)
        log(f"    {name}: " + ", ".join(f"{k.split(' ')[0]}={v:.3f}" for k, v in pr))

    cols = ["variant", "model", "ROC-AUC", "PR-AUC", "ap_lo", "ap_hi", "auc_lo", "auc_hi"]
    pd.concat(tabs)[cols].to_csv(xo / "e8_protocol.csv", index=False)
    pd.concat(diffs).to_csv(xo / "e8_paired.csv", index=False)
    pd.DataFrame(info).to_csv(xo / "e8_setup.csv", index=False)

    log("E8b test firms seen vs not seen in training (main variant)")
    S, preds, cfg = kept["main"]
    te = S["test"].meta.reset_index(drop=True)
    seen = te["firm_id"].isin(set(S["train"].meta["firm_id"])).to_numpy()
    rows = []
    for group, mask in (("seen in training", seen), ("new firms", ~seen)):
        sub = te[mask].reset_index(drop=True)
        tab, _ = score(sub, {k: p[mask] for k, p in preds.items()}, cfg.seed)
        tab = tab.assign(
            group=group,
            windows=len(sub),
            firms=sub["firm_id"].nunique(),
            failures=int(sub["y"].sum()),
            base_rate=sub["y"].mean(),
        )
        rows.append(tab)
    e8b = pd.concat(rows)[["group", "model", "windows", "firms", "failures", "base_rate", "PR-AUC", "ap_lo", "ap_hi"]]
    e8b.to_csv(xo / "e8_unseen_firms.csv", index=False)

    main_tab = pd.read_csv(out / "metrics_test.csv").set_index("model")["PR-AUC"]
    rep = tabs[0].set_index("model")["PR-AUC"]
    summary.update(
        reproduces_main=bool(np.allclose(rep[main_tab.index], main_tab, atol=1e-9)),
        strict_params=dict(window=strict_cfg.window, min_gr=strict_cfg.min_gr, top_k=strict_cfg.top_k),
        runtime_min=(time.time() - T0) / 60,
    )
    sfile.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"done in {summary['runtime_min']:.1f} min, reproduces main: {summary['reproduces_main']}")
    return summary
