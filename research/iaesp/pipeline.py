"""End-to-end experiment: data -> industry-aware symbols -> sequences -> ESP mining ->
early-warning models -> evaluation, ablation, model selection -> figures, report, artefacts.

Protocol (no test leakage):
  train  (t <= train_end) : mining + model fitting
  valid  (train_end < t <= valid_end) : choose W, rho, top_k; set alarm thresholds
  test   (t > valid_end) : touched once, for the reported numbers
"""

from __future__ import annotations

import dataclasses
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data_io, plots, report
from . import evaluate as ev
from . import symbolize as sy
from .config import Config
from .models import GBDT, CAEPModel, ESPLogit, ESPMiner, Hybrid, LogitRatios
from .sequences import Windows, build_windows

GRID_W = (3, 4, 5)
GRID_RHO = (1.5, 2.0, 3.0, 5.0)
GRID_TOPK = (10, 20, 40, 80, 150, 300)
REF_M4 = "M4 Hybrid (B4+IA-ESP)"
REF_M3 = "M3 IA-ESP-LR"
# the web app serves one model. On validation B2 and M4 are nearly tied (PR-AUC .182 vs .184);
# B2 is served because it is simpler (no pattern mining needed to score).  This choice was
# fixed after the test numbers had been seen, which the report says.  Matched ESPs are shown
# next to its score as related signals; they are not inputs of B2.
DEPLOYED = "B2 GBDT-Raw+Lags"
SERVED_MODELS = (DEPLOYED,)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def collapse_order(ws: Windows) -> Windows:
    """Ablation: forget the order of events (the whole window becomes one itemset)."""
    return Windows(ws.meta, ws.X.any(1, keepdims=True), ws.rows, ws.vocab)


def split_windows(panel, items, vocab, cfg):
    ws = build_windows(panel, items, vocab, cfg)
    return ws, {s: ws.subset(ws.meta["split"] == s) for s in ("train", "valid", "test")}


def select_on_validation(panel, items, vocab, cfg) -> pd.DataFrame:
    """Grid over window W x growth-rate threshold rho, scored by validation PR-AUC of IA-ESP-LR.
    Mining runs once per W; rho only changes the post-mining filter."""
    recs = []
    for W in GRID_W:
        cw = dataclasses.replace(cfg, window=W)
        _, S = split_windows(panel, items, vocab, cw)
        res = None
        for rho in GRID_RHO:
            c = dataclasses.replace(cw, min_gr=rho)
            mn = ESPMiner(c, True).fit(S["train"], res=res)
            res = mn.res
            p = ESPLogit(c, mn).fit(S["train"]).predict(S["valid"])
            recs.append(
                dict(window=W, min_gr=rho, **ev.metrics(S["valid"].meta["y"].to_numpy(), p), n_esp=len(mn.esps))
            )
            log(f"    W={W} rho={rho:g}: valid PR-AUC={recs[-1]['PR-AUC']:.3f}")
    return pd.DataFrame(recs)


def _alarm_run_start(fs: pd.DataFrame, thr: float, before: int) -> int | None:
    """First year of the uninterrupted alarm run that ends right before distress."""
    s = fs[fs["t"] < before].sort_values("t")
    start = None
    for t, p in zip(s["t"][::-1], s["p"][::-1], strict=True):
        if p >= thr:
            start = int(t)
        else:
            break
    return start


def _matched_lists(miner: ESPMiner, M: np.ndarray, industry: np.ndarray) -> list[str]:
    buckets: list[list[str]] = [[] for _ in range(len(industry))]
    for r in miner.selected.itertuples():
        hit = M[:, miner.col_of[r.pid]] & ((industry == r.stratum) | (r.stratum == "ALL"))
        for i in np.flatnonzero(hit):
            buckets[i].append(str(r.pid))
    return [";".join(b) for b in buckets]


def run(cfg: Config, ablation: bool = True, selection: bool = True) -> dict:
    out, figs = cfg.out, cfg.out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    T0 = time.time()

    # ------------------------------------------------------------ 1. data
    log("1/9 loading data")
    panel = data_io.load(cfg)
    panel = sy.add_changes(sy.winsorize(panel, cfg), cfg)
    panel = pd.concat([panel, sy.industry_relative_z(panel, cfg)], axis=1).reset_index(drop=True)
    log(
        f"    {len(panel):,} firm-years, {panel.firm_id.nunique():,} firms, "
        f"{int(panel.distress.sum())} distress events, {panel.industry.nunique()} industries"
    )

    # ------------------------------------------------------------ 2. symbols
    log("2/9 industry-aware vs global symbolization")
    items_ia, vocab = sy.symbolize(panel, cfg, "industry")
    items_gl, _ = sy.symbolize(panel, cfg, "global")
    for k, v in enumerate(vocab):
        panel[v] = items_ia[:, k]

    # ------------------------------------------------------------ 3. model selection (validation only)
    sens = None
    if selection:
        log("3/9 selecting window W and growth-rate threshold rho on validation")
        sens = select_on_validation(panel, items_ia, vocab, cfg)
        best = sens.loc[sens["PR-AUC"].idxmax()]
        cfg.window, cfg.min_gr = int(best.window), float(best.min_gr)
        log(f"    chosen W={cfg.window}, rho={cfg.min_gr:g}")
        sens.to_csv(out / "selection_w_rho.csv", index=False)

    ws_ia, S = split_windows(panel, items_ia, vocab, cfg)
    _, G = split_windows(panel, items_gl, vocab, cfg)
    split_stats = ws_ia.meta.groupby("split")["y"].agg(windows="size", positives="sum", rate="mean")
    log("    " + split_stats.to_string().replace("\n", "\n    "))
    tr, va, te = S["train"], S["valid"], S["test"]

    # ------------------------------------------------------------ 4. mining + top_k + models
    log("4/9 mining ESPs (train only), choosing top_k on validation, fitting models")
    res_ia, tuning = None, []
    for k in GRID_TOPK:
        ck = dataclasses.replace(cfg, top_k=k)
        mn = ESPMiner(ck, True).fit(tr, res=res_ia)
        res_ia = mn.res
        tuning.append(dict(top_k=k, **ev.metrics(va.meta["y"].to_numpy(), ESPLogit(ck, mn).fit(tr).predict(va))))
    tuning = pd.DataFrame(tuning)
    cfg.top_k = int(tuning.loc[tuning["PR-AUC"].idxmax(), "top_k"])
    log(
        f"    top_k={cfg.top_k}  (valid PR-AUC by k: {dict(zip(tuning.top_k, tuning['PR-AUC'].round(3), strict=True))})"
    )

    m1 = CAEPModel(cfg, industry_aware=False).fit(G["train"])
    m2 = CAEPModel(cfg, industry_aware=True)
    m2.miner.fit(tr, res=res_ia)
    m2.inds = sorted(tr.meta["industry"].unique())
    m2.fit_head(tr)
    miner = m2.miner
    m3 = ESPLogit(cfg, miner).fit(tr)
    m4 = Hybrid(cfg, miner).fit(tr, panel)
    b1 = LogitRatios(cfg).fit(tr, panel)
    b2 = GBDT(cfg, "raw").fit(tr, panel)
    b3 = GBDT(cfg, "norm").fit(tr, panel)
    b4 = GBDT(cfg, "both").fit(tr, panel)
    models = [(b1, False), (b2, False), (b3, False), (b4, False), (m1, True), (m2, False), (m3, False), (m4, False)]

    def predict(split):
        return {m.name: m.predict(G[split] if glob else S[split], panel) for m, glob in models}

    # ------------------------------------------------------------ 5. evaluation
    log("5/9 evaluating: validation (thresholds) and test (final numbers)")
    pv, pt = predict("valid"), predict("test")
    yv, yt = va.meta["y"].to_numpy(), te.meta["y"].to_numpy()
    val_table = pd.DataFrame([{"model": k, **ev.metrics(yv, p)} for k, p in pv.items()])
    test_table = pd.DataFrame([{"model": k, **ev.metrics(yt, p)} for k, p in pt.items()])
    log("\n" + test_table[["model", "ROC-AUC", "PR-AUC", "Recall@5%"]].round(4).to_string(index=False))
    log(f"    firm-clustered bootstrap ({cfg.n_boot} resamples)")
    ci, diff_m4 = ev.bootstrap(te.meta, pt, REF_M4, cfg.n_boot, cfg.seed)
    _, diff_m3 = ev.bootstrap(te.meta, pt, REF_M3, cfg.n_boot, cfg.seed)
    diffs = pd.concat([diff_m4, diff_m3], ignore_index=True)
    neg_v = yv == 0
    thr = {k: float(np.quantile(p[neg_v], 1 - cfg.alarm_fpr)) for k, p in pv.items()}
    lead = ev.lead_time(te.meta, pt, thr)

    # ------------------------------------------------------------ 6. interpretation
    log("6/9 pattern interpretation")
    coefs = m3.coefficients()

    # ------------------------------------------------------------ 7. ablation
    abl = None
    if ablation:
        log("7/9 ablation (each variant re-mined on train, scored on test with ESP-LR)")
        variants = [
            ("Full IA-ESP-LR", tr, te, dict(industry_aware=True), m3),
            ("- industry-relative symbols", G["train"], G["test"], dict(industry_aware=True), None),
            ("- per-industry mining", tr, te, dict(industry_aware=False), None),
            ("- Bayesian shrinkage", tr, te, dict(industry_aware=True, shrink=False), None),
            ("- FDR control", tr, te, dict(industry_aware=True, fdr=False), None),
            ("- productivity pruning", tr, te, dict(industry_aware=True, productive=False), None),
            ("- sequence order (itemsets)", collapse_order(tr), collapse_order(te), dict(industry_aware=True), None),
        ]
        recs = []
        for name, wtr, wte, kw, fitted in variants:
            if fitted is None:
                mn = ESPMiner(cfg, **kw)
                mn.fit(wtr, res=miner.res if kw.get("industry_aware") and wtr is tr else None)
                fitted = ESPLogit(cfg, mn, name).fit(wtr)
            p = fitted.predict(wte)
            reused = fitted.miner.res is miner.res
            recs.append(
                {
                    "variant": name,
                    **ev.metrics(wte.meta["y"].to_numpy(), p),
                    "n_frequent": len(fitted.miner.res.patterns),
                    "mine_s": miner.res.seconds if reused else fitted.miner.res.seconds,
                    "min_sup_used": fitted.miner.min_sup_used,
                    "n_esp": len(fitted.miner.esps),
                    "n_features": len(fitted.miner.selected),
                }
            )
            log(f"    {name:32s} PR-AUC={recs[-1]['PR-AUC']:.4f}  AUC={recs[-1]['ROC-AUC']:.4f}")
        abl = pd.DataFrame(recs)

    # ------------------------------------------------------------ 8. figures + case study
    log("8/9 figures")
    plots.industry_levels(panel, figs / "01_industry_levels.png")
    plots.distress_heatmap(panel, figs / "02_distress_heatmap.png")
    plots.esp_heatmap(miner, figs / "03_esp_heatmap.png")
    plots.specificity(miner, figs / "04_specificity.png")
    plots.roc_pr(yt, pt, figs / "05_roc_pr.png")
    plots.metric_ci(test_table, ci, figs / "06_metric_ci.png")
    plots.lead_time(lead, figs / "07_lead_time.png", ["B4 GBDT-Raw+IndNorm", "M1 G-ESP (CAEP)", REF_M3, REF_M4])
    if abl is not None:
        plots.ablation(abl, figs / "08_ablation.png")

    all_meta = ws_ia.meta.reset_index(drop=True)
    preds_all = {m.name: m.predict(ws_ia, panel) for m, _ in models if m.name in (*SERVED_MODELS, REF_M3)}
    case = None
    mt = te.meta.assign(p=pt[REF_M3])
    cand_firms = mt[(mt.ytd == 2) & (mt.p >= thr[REF_M3])]["firm_id"].unique()
    best_case = None
    # illustrative case (not a metric): a firm that looked healthy (>= 2 years below the threshold),
    # then stayed in alarm from 1-4 years before the event; prefer no earlier false alarm and a ~3-year lead
    for fid in cand_firms:
        fs = all_meta[all_meta.firm_id == fid].assign(p=preds_all[REF_M3][(all_meta.firm_id == fid).to_numpy()])
        dyear = int(panel.loc[(panel.firm_id == fid) & (panel.distress == 1), "year"].min())
        start = _alarm_run_start(fs, thr[REF_M3], dyear)
        if start is None or not 1 <= dyear - start <= 4:
            continue
        early = fs[fs.t < start]["p"]
        false_alarms, clean = int((early >= thr[REF_M3]).sum()), int((early < thr[REF_M3]).sum())
        if clean < 2:
            continue
        score = (false_alarms, abs(dyear - start - 3), -clean)
        if best_case is None or score < best_case[0]:
            best_case = (score, fid, fs, dyear, start)
    if best_case is not None:
        _, fid, fs, dyear, start = best_case
        ind = fs.iloc[0]["industry"]
        fp = panel[panel.firm_id == fid].sort_values("year")
        top_items = (
            miner.esps[miner.esps.stratum == ind]
            .head(cfg.top_k)["pattern"]
            .str.findall(r"[A-Z]+_[a-z]+")
            .explode()
            .value_counts()
            .index[:8]
            .tolist()
        )
        plots.case_study(
            fp,
            fs,
            top_items,
            thr[REF_M3],
            figs / "10_case_study.png",
            f"Case study: firm {fid} ({ind}) - IA-ESP-LR risk score over time",
        )
        case = dict(
            firm_id=str(fid),
            industry=ind,
            distress_year=dyear,
            alarm_run_start=start,
            lead_years=dyear - start,
            earlier_false_alarms=best_case[0][0],
        )

    # ------------------------------------------------------------ 9. artefacts + report
    log("9/9 writing artefacts, model bundle and report")
    results = dict(
        config=cfg.to_dict(),
        split=split_stats.reset_index().to_dict("records"),
        mining=dict(
            ia_patterns=len(miner.res.patterns),
            ia_seconds=miner.res.seconds,
            gl_patterns=len(m1.miner.res.patterns),
            gl_seconds=m1.miner.res.seconds,
            n_esp_ia=len(miner.esps),
            n_esp_gl=len(m1.miner.esps),
        ),
        thresholds=thr,
        case=case,
        runtime_min=(time.time() - T0) / 60,
    )
    (out / "results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    test_table.to_csv(out / "metrics_test.csv", index=False)
    val_table.to_csv(out / "metrics_valid.csv", index=False)
    ci.to_csv(out / "bootstrap_ci.csv")
    diffs.to_csv(out / "paired_tests.csv", index=False)
    lead.to_csv(out / "lead_time.csv", index=False)
    tuning.to_csv(out / "topk_tuning.csv", index=False)
    miner.esps.to_csv(out / "esp_industry_aware.csv", index=False)
    m1.miner.esps.to_csv(out / "esp_global.csv", index=False)
    miner.selected.to_csv(out / "esp_selected.csv", index=False)
    coefs.to_csv(out / "esp_lr_coefficients.csv", index=False)
    if abl is not None:
        abl.to_csv(out / "ablation.csv", index=False)

    allw = all_meta.copy()
    for name in SERVED_MODELS:
        allw[name] = preds_all[name]
    allw["matched"] = _matched_lists(miner, miner.match_matrix(ws_ia), allw["industry"].to_numpy())
    allw.to_csv(out / "predictions.csv.gz", index=False)
    keep = ["firm_id", "year", "industry", *cfg.ratios, *[f"d_{r}" for r in cfg.ratios], "distress", *vocab]
    panel[keep].to_csv(out / "panel.csv.gz", index=False)

    # everything the web API needs to score a firm that is not in the panel
    bundle = dict(
        cfg=cfg,
        vocab=vocab,
        miner=miner,
        esp_lr=m3,
        caep=m2,
        gbdt=b2,
        deployed=DEPLOYED,
        thresholds=thr,
        peers=panel[["industry", "year", *cfg.ratios, *[f"d_{r}" for r in cfg.ratios]]].copy(),
    )
    with open(out / "model_bundle.pkl", "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)

    report.write(out, results, test_table, val_table, ci, diffs, lead, miner, coefs, abl, sens, tuning)
    log(f"done in {(time.time() - T0) / 60:.1f} min -> {out / 'REPORT.md'}")
    return results


def load_bundle(out_dir: str | Path) -> dict:
    with open(Path(out_dir) / "model_bundle.pkl", "rb") as f:
        return pickle.load(f)
