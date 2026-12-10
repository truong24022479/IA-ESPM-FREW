"""E9  2 x 2 design: symbolization (market-wide vs industry-relative) x mining (pooled vs
per-industry), on the main run's windows and hyper-parameters (`iaesp e9`).

Every cell uses the same scorer (ESP-LR with industry intercepts) and the same top_k, so
the cells differ only in the two factors.  Per-industry mining keeps top_k ESPs for every
industry and therefore has many more features than pooled mining; the "same budget" rows
give pooled mining as many features as its per-industry counterpart.
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import pandas as pd

from . import evaluate as ev
from .config import OUT_DIR
from .experiments import _windows, load_context
from .models import ESPLogit, ESPMiner

BOOT = 500
REF = "D industry-relative + per-industry"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(out_dir: str | Path = OUT_DIR) -> dict:
    T0 = time.time()
    ctx = load_context(out_dir)
    cfg = ctx["cfg"]
    xo = ctx["out"] / "experiments"
    xo.mkdir(parents=True, exist_ok=True)
    S, G = _windows(ctx, cfg)

    cells = [  # name, symbols, mining, windows, industry_aware
        ("A market-wide + pooled", "market-wide", "pooled", G, False),
        ("B industry-relative + pooled", "industry-relative", "pooled", S, False),
        ("C market-wide + per-industry", "market-wide", "per-industry", G, True),
        (REF, "industry-relative", "per-industry", S, True),
    ]
    recs, preds, fitted = [], {}, {}
    for name, sym, how, W, ia in cells:
        mn = ESPMiner(cfg, ia).fit(W["train"])
        fitted[name] = mn
        preds[name] = ESPLogit(cfg, mn, name).fit(W["train"]).predict(W["test"])
        recs.append(dict(cell=name, symbols=sym, mining=how, budget="top_k per stratum", n_features=len(mn.selected)))
        log(f"    {name}: {len(mn.selected)} features")

    for pooled, per_ind in (
        ("A market-wide + pooled", "C market-wide + per-industry"),
        ("B industry-relative + pooled", REF),
    ):
        k = len(fitted[per_ind].selected)
        W = G if pooled.startswith("A") else S
        mn = ESPMiner(dataclasses.replace(cfg, top_k=k), False).fit(W["train"], res=fitted[pooled].res)
        name = f"{pooled}, same budget"
        preds[name] = ESPLogit(cfg, mn, name).fit(W["train"]).predict(W["test"])
        recs.append(
            dict(
                cell=name,
                symbols=recs[0 if pooled.startswith("A") else 1]["symbols"],
                mining="pooled",
                budget=f"{k} features (= {per_ind.split()[0]})",
                n_features=len(mn.selected),
            )
        )
        log(f"    {name}: {len(mn.selected)} features")

    te = S["test"].meta  # S and G share the same test windows (same rows, different symbols)
    assert (te["firm_id"].to_numpy() == G["test"].meta["firm_id"].to_numpy()).all()
    y = te["y"].to_numpy()
    ci, d = ev.bootstrap(te, preds, REF, BOOT, cfg.seed)
    tab = pd.DataFrame(recs)
    tab = tab.assign(**{m: [ev.metrics(y, preds[c])[m] for c in tab["cell"]] for m in ("PR-AUC", "ROC-AUC")})
    tab = tab.merge(ci, left_on="cell", right_index=True)
    tab.to_csv(xo / "e9_factorial.csv", index=False)
    d[d["metric"] == "PR-AUC"].drop(columns="metric").to_csv(xo / "e9_paired.csv", index=False)
    summary = dict(runtime_min=(time.time() - T0) / 60, top_k=cfg.top_k, window=cfg.window)
    (xo / "e9_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log("\n" + tab[["cell", "n_features", "PR-AUC", "ap_lo", "ap_hi"]].round(3).to_string(index=False))
    return summary
