"""Redraw the report figures from saved results (`iaesp figures`), without re-running the pipeline.

Reads results.json, model_bundle.pkl, the saved CSVs of `iaesp run`, `iaesp experiments`, `iaesp e7`
and `iaesp e11`; the ROC / precision-recall curves need the test scores of the eight models, so
those models are re-fitted with the saved configuration (same seed, same numbers as the main run).
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score

from . import plots
from .config import OUT_DIR
from .experiments import M3, load_context
from .pipeline import REF_M3, REF_M4, split_windows
from .protocol import POOLED, fit_predict, prepare, windows

GLR = POOLED


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def case_figure(ctx, bundle, res, figs: Path) -> None:
    cfg, panel, vocab = ctx["cfg"], ctx["panel"].copy(), ctx["vocab"]
    for k, v in enumerate(vocab):
        panel[v] = ctx["items_ia"][:, k]
    ws_all, _ = split_windows(panel, ctx["items_ia"], vocab, cfg)
    case = res["case"]
    fid, ind = case["firm_id"], case["industry"]
    mask = (ws_all.meta["firm_id"] == fid).to_numpy()
    fw = ws_all.subset(mask)
    fs = fw.meta.assign(p=bundle["esp_lr"].predict(fw, panel))
    fp = panel[panel.firm_id == fid].sort_values("year")
    miner = bundle["miner"]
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
        res["thresholds"][REF_M3],
        figs / "10_case_study.png",
        f"Doanh nghiệp {fid} ({ind}): điểm rủi ro M3 theo năm quan sát",
    )


def run(out_dir: str | Path = OUT_DIR) -> list[str]:
    out = Path(out_dir)
    figs, xo = out / "figures", out / "experiments"
    ctx = load_context(out)
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    with open(out / "model_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)
    done = []

    log("data figures")
    plots.industry_levels(ctx["panel"], figs / "01_industry_levels.png")
    plots.distress_heatmap(ctx["panel"], figs / "02_distress_heatmap.png")
    plots.esp_heatmap(bundle["miner"], figs / "03_esp_heatmap.png")
    plots.specificity(bundle["miner"], figs / "04_specificity.png")
    done += ["01", "02", "03", "04"]

    log("main-run figures from saved tables")
    test = pd.read_csv(out / "metrics_test.csv")
    ci = pd.read_csv(out / "bootstrap_ci.csv", index_col=0)
    plots.metric_ci(test, ci, figs / "06_metric_ci.png")
    lead = pd.read_csv(out / "lead_time.csv")
    plots.lead_time(lead, figs / "07_lead_time.png", ["B4 GBDT-Raw+IndNorm", "M1 G-ESP (CAEP)", REF_M3, REF_M4])
    if (out / "ablation.csv").exists():
        plots.ablation(pd.read_csv(out / "ablation.csv"), figs / "08_ablation.png")
    done += ["06", "07", "08"]

    log("case study")
    case_figure(ctx, bundle, res, figs)
    done.append("10")

    log("experiment figures")
    e1 = pd.read_csv(xo / "e1_per_industry.csv")
    rho, p = stats.spearmanr(e1["train_failures"], e1["diff"])
    e1.attrs["spearman"] = (float(rho), float(p))
    plots.per_industry(e1, figs / "11_per_industry.png")
    e2 = pd.read_csv(xo / "e2_replication_summary.csv")
    plots.replication(e2[e2["scope"].str.startswith("top")], figs / "12_replication.png")
    plots.learning_curve(pd.read_csv(xo / "e4_learning_curve.csv"), figs / "13_learning_curve.png", M3, GLR)
    e3 = xo / (
        "e11c_random_partitions.csv" if (xo / "e11c_random_partitions.csv").exists() else "e3_random_partitions.csv"
    )
    plots.partitions(pd.read_csv(e3), figs / "14_random_partitions.png")
    plots.scalability(
        pd.read_csv(xo / "e7c_min_sup.csv"),
        pd.read_csv(xo / "e7d_data_size.csv"),
        pd.read_csv(xo / "e7e_max_items.csv"),
        figs / "15_scalability.png",
    )
    done += ["11", "12", "13", "14", "15"]

    log("ROC / PR curves (re-fitting the eight models with the saved configuration)")
    cfg = ctx["cfg"]
    d = prepare(cfg, None)
    S, G = windows(d, cfg)
    preds = fit_predict(d, cfg, S, G)
    preds.pop(POOLED, None)
    y = S["test"].meta["y"].to_numpy()
    for k, v in preds.items():
        want = float(test.set_index("model").loc[k, "PR-AUC"])
        got = average_precision_score(y, v)
        if abs(got - want) > 1e-9:
            log(f"    warning: {k} PR-AUC {got:.4f} differs from metrics_test.csv {want:.4f}")
    plots.roc_pr(y, preds, figs / "05_roc_pr.png")
    done.append("05")
    log(f"redrew figures {', '.join(sorted(done))} -> {figs}")
    return done
