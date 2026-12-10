"""REST endpoints of the Hành trình khai phá (the research part of the web app).

The application pages (overview, alerts, firm, scoring) only show the deployed model.  The
Lab pages expose the research behind it: the data and its symbolization, the miner and its
efficiency (E7), the contrast statistics that turn frequent patterns into ESPs, the eight-model
comparison with ablation, and the follow-up experiments E1-E11.  Everything is read from the
files written by `iaesp run`, `iaesp experiments`, `iaesp e7` ... `iaesp e10`; nothing is recomputed on test.
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd
from fastapi import FastAPI

from iaesp.config import RATIOS

CODE = {v: k for k, v in RATIOS.items()}  # ROA -> roa


def register(app: FastAPI, store, clean, records) -> None:
    out = store.out
    xo = out / "experiments"

    def rec(path, **kw):
        p = out / path
        return records(pd.read_csv(p, **kw)) if p.exists() else None

    def summary_json(name):
        p = xo / name
        return clean(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else None

    # ---------------------------------------------------------------- 1 data + symbols
    @lru_cache(maxsize=1)
    def data_section():
        cfg = store.results["config"]
        p = store.panel
        h = cfg["horizon"]
        first = p[p["distress"] == 1].groupby("firm_id")["year"].min()
        ratios = cfg["ratios"]
        # the panel keeps a row for the filing year itself, which has no statements: drop such rows
        p = p.assign(dyear=p["firm_id"].map(first))[p[ratios].notna().any(axis=1)]
        # firm-years in the `horizon` years before a filing vs every other firm-year
        pre = (p["dyear"] - p["year"]).between(1, h)
        kinds = ("lo", "hi", "dn", "up")
        items = [c for c in p.columns if "_" in c and c.split("_")[0] in CODE and c.split("_")[1] in kinds]
        freq = []
        for it in items:
            col = p[it].astype(bool)
            a, b = col[pre].mean(), col[~pre & p["dyear"].isna()].mean()
            freq.append(dict(item=it, pre=a, healthy=b, lift=a / b if b > 0 else None))
        ind = (
            p.groupby("industry")
            .agg(firms=("firm_id", "nunique"), firm_years=("year", "size"))
            .join(p.drop_duplicates("firm_id").groupby("industry")["dyear"].count().rename("filings"))
            .reset_index()
        )
        ind["filing_rate"] = ind["filings"] / ind["firms"]
        years = range(int(p["year"].min()), int(max(p["year"].max(), first.max())) + 1)
        by_year = pd.DataFrame(
            {"firms": p.groupby("year")["firm_id"].nunique(), "filings": first.value_counts()}, index=years
        ).fillna(0)
        by_year.index.name = "year"
        # industry thresholds of each ratio level: the 20th / 80th percentile over all years
        q = p.groupby("industry")[ratios].quantile([cfg["low_q"], cfg["high_q"]]).unstack()
        thr = [
            dict(industry=i, ratio=r, lo=q.loc[i, (r, cfg["low_q"])], hi=q.loc[i, (r, cfg["high_q"])])
            for i in q.index
            for r in ratios
        ]
        missing = {r: float(p[r].isna().mean()) for r in ratios}
        case = (store.results.get("case") or {}).get("firm_id")
        example = None
        if case is not None:
            ex = p[p["firm_id"].astype(str) == str(case)].sort_values("year").tail(6)
            example = dict(
                firm_id=str(case),
                industry=ex["industry"].iloc[0],
                distress_year=None if pd.isna(ex["dyear"].iloc[0]) else int(ex["dyear"].iloc[0]),
                rows=[
                    dict(
                        year=int(r.year),
                        ratios={k: r[k] for k in ratios},
                        events=[it for it in items if bool(r[it])],
                    )
                    for _, r in ex.iterrows()
                ],
            )
        return clean(
            dict(
                n_firms=int(p["firm_id"].nunique()),
                n_firm_years=int(len(p)),
                n_filings=int(first.size),
                years=[int(p["year"].min()), int(p["year"].max())],
                n_items=len(items),
                ratios=ratios,
                codes={r: RATIOS.get(r, r.upper()) for r in ratios},
                low_q=cfg["low_q"],
                high_q=cfg["high_q"],
                min_peer_group=cfg["min_peer_group"],
                window=cfg["window"],
                horizon=h,
                split=store.results["split"],
                train_end=cfg["train_end"],
                valid_end=cfg["valid_end"],
                by_industry=records(ind),
                by_year=records(by_year.reset_index()),
                items=sorted(freq, key=lambda d: -(d["lift"] or 0)),
                thresholds=thr,
                missing=missing,
                example=example,
            )
        )

    @app.get("/api/lab/data", tags=["lab"])
    def lab_data():
        """Dataset profile, industry thresholds of the symbols, item frequencies before a filing."""
        return data_section()

    # ---------------------------------------------------------------- 2 miner + E7
    @app.get("/api/lab/mining", tags=["lab"])
    def lab_mining():
        cfg = store.results["config"]
        res = store.bundle["miner"].res
        lens = pd.Series([sum(len(e) for e in pt) for pt in res.patterns]).value_counts().sort_index()
        elems = pd.Series([len(pt) for pt in res.patterns]).value_counts().sort_index()
        return clean(
            dict(
                config={k: cfg[k] for k in ("window", "min_sup", "min_count", "max_items", "max_gap", "seed")},
                mining=store.results["mining"],
                train_sequences=next(x["windows"] for x in store.results["split"] if x["split"] == "train"),
                n_items=len(res.vocab),
                strata=[
                    dict(stratum=g, healthy=int(res.totals[2 * i]), distressed=int(res.totals[2 * i + 1]))
                    for i, g in enumerate(res.groups)
                ],
                nodes=int(res.nodes),
                by_length=[dict(length=int(k), n=int(v)) for k, v in lens.items()],
                by_elements=[dict(elements=int(k), n=int(v)) for k, v in elems.items()],
                e7=dict(
                    summary=summary_json("e7_summary.json"),
                    correctness=rec("experiments/e7a_correctness.csv"),
                    one_pass=rec("experiments/e7b_one_pass.csv"),
                    min_sup=rec("experiments/e7c_min_sup.csv"),
                    data_size=rec("experiments/e7d_data_size.csv"),
                    max_items=rec("experiments/e7e_max_items.csv"),
                    spmf=rec("experiments/e7f_spmf.csv"),
                ),
            )
        )

    # ---------------------------------------------------------------- 3 contrast + ESP
    @lru_cache(maxsize=1)
    def contrast_section():
        cfg = store.results["config"]
        m = store.bundle["miner"]
        st, res = m.stats, m.res
        n1 = res.totals[1::2]
        frequent = st["raw_pos"] >= np.maximum(m.min_sup_used * n1, 1)[None, :]
        steps = [("frequent", frequent)]
        steps.append((f"GR ≥ {cfg['min_gr']:g}", steps[-1][1] & (st["gr"] >= cfg["min_gr"])))
        steps.append((f"q ≤ {cfg['alpha_fdr']:g} (BH-FDR)", steps[-1][1] & (st["qval"] <= cfg["alpha_fdr"])))
        steps.append(("productive", steps[-1][1] & st["productive"]))
        funnel = [dict(step=s, pairs=int(mask.sum())) for s, mask in steps]
        per_stratum = [
            dict(stratum=g, **{s: int(mask[:, i].sum()) for s, mask in steps}) for i, g in enumerate(res.groups)
        ]
        e = store.esp
        by_type = e.groupby("type").size().to_dict()
        strata_type = e.groupby(["stratum", "type"]).size().unstack(fill_value=0).reset_index()
        bins = np.array([1.5, 2, 3, 5, 10, 20, 50, np.inf])
        gr_hist = [
            dict(lo=float(bins[i]), hi=None if np.isinf(bins[i + 1]) else float(bins[i + 1]), n=int(c))
            for i, c in enumerate(np.histogram(e["gr"].clip(upper=1e6), bins)[0])
        ]
        rng = np.random.default_rng(0)
        pts = e if len(e) <= 1500 else e.iloc[np.sort(rng.choice(len(e), 1500, replace=False))]
        scatter = pts[["stratum", "type", "supp_pos", "supp_neg", "gr", "pattern"]]
        # a worked example: the strongest pooled ESP, with its raw counts
        top = e[e["stratum"] == "ALL"].iloc[0]
        g = res.groups.index("ALL")
        ex = dict(
            pattern=top["pattern"],
            count_pos=int(top["count_pos"]),
            count_neg=int(top["count_neg"]),
            n_pos=int(res.totals[2 * g + 1]),
            n_neg=int(res.totals[2 * g]),
            supp_pos=top["supp_pos"],
            supp_neg=top["supp_neg"],
            gr=top["gr"],
            q=top["q"],
            p_het=top["p_het"],
            type=top["type"],
        )
        # shrinkage in a small industry: raw vs shrunk support for its top ESP
        small = min((s for s in res.groups if s != "ALL"), key=lambda s: res.totals[2 * res.groups.index(s) + 1])
        ks = e[e["stratum"] == small].head(5)
        shrink = []
        gi = res.groups.index(small)
        for _, r in ks.iterrows():
            k = int(r["pid"])
            raw_p = st["raw_pos"][k, gi] / res.totals[2 * gi + 1]
            raw_n = st["raw_neg"][k, gi] / res.totals[2 * gi]
            shrink.append(
                dict(
                    pattern=r["pattern"],
                    raw_gr=raw_p / raw_n if raw_n > 0 else None,
                    gr=r["gr"],
                    raw_supp_pos=raw_p,
                    supp_pos=r["supp_pos"],
                    pooled_supp_pos=st["s1"][k, -1],
                )
            )
        top_ind = (
            e[e["stratum"] != "ALL"]
            .groupby("stratum", group_keys=False)
            .head(3)[["stratum", "pattern", "gr", "supp_pos", "supp_neg", "type", "q"]]
        )
        return clean(
            dict(
                min_gr=cfg["min_gr"],
                alpha=cfg["alpha_fdr"],
                shrink_m=cfg["shrink_m"],
                productive_margin=cfg["productive_margin"],
                n_patterns=len(res.patterns),
                n_strata=len(res.groups),
                funnel=funnel,
                per_stratum=per_stratum,
                n_esp=int(len(e)),
                n_unique=int(e["pid"].nunique()),
                by_type=by_type,
                strata_type=records(strata_type),
                gr_hist=gr_hist,
                scatter=records(scatter),
                example=ex,
                shrink=dict(stratum=small, n_pos=int(res.totals[2 * gi + 1]), rows=shrink),
                top_industry=records(top_ind),
                selection=rec("selection_w_rho.csv"),
                topk=rec("topk_tuning.csv"),
            )
        )

    @app.get("/api/lab/contrast", tags=["lab"])
    def lab_contrast():
        """From frequent patterns to ESPs: the filter funnel, growth rates, shrinkage, selection."""
        return contrast_section()

    # ---------------------------------------------------------------- 4 models + ablation
    @app.get("/api/lab/models", tags=["lab"])
    def lab_models():
        test, ci = store.csv("metrics_test.csv"), store.csv("bootstrap_ci.csv", index_col=0)
        test = test.merge(ci, left_on="model", right_index=True, how="left")
        return dict(
            test=records(test),
            valid=rec("metrics_valid.csv"),
            paired=rec("paired_tests.csv"),
            lead=rec("lead_time.csv"),
            ablation=rec("ablation.csv"),
            ablation_ci=rec("experiments/e11b_ablation_intervals.csv"),
            deployed=store.bundle["deployed"],
            e8=dict(
                protocol=rec("experiments/e8_protocol.csv"),
                setup=rec("experiments/e8_setup.csv"),
                paired=rec("experiments/e8_paired.csv"),
                unseen=rec("experiments/e8_unseen_firms.csv"),
                summary=summary_json("e8_summary.json"),
            ),
            e10a=rec("experiments/e10a_permutation.csv"),
        )

    # ---------------------------------------------------------------- 5 experiments E1-E6, E9, E10
    @app.get("/api/lab/experiments", tags=["lab"])
    def lab_experiments():
        e1 = rec("experiments/e1_per_industry.csv")
        return dict(
            summary=summary_json("summary.json"),
            e1=e1,
            e2=rec("experiments/e2_replication_summary.csv"),
            e3=rec("experiments/e11c_random_partitions.csv") or rec("experiments/e3_random_partitions.csv"),
            e4=rec("experiments/e4_learning_curve.csv"),
            e5_selection=rec("experiments/e5_hb_selection.csv"),
            e5_test=rec("experiments/e5_hb_test.csv"),
            e5_paired=rec("experiments/e5_hb_paired.csv"),
            e6=rec("experiments/e6_robustness.csv"),
            e9=rec("experiments/e9_factorial.csv"),
            e9_paired=rec("experiments/e9_paired.csv"),
            e10=dict(
                summary=summary_json("e10_summary.json"),
                stability=rec("experiments/e10b_stability_summary.csv"),
                stability_by_industry=rec("experiments/e10b_stability_by_industry.csv"),
                stable_test=rec("experiments/e10b_test.csv"),
                stable_paired=rec("experiments/e10b_paired.csv"),
                hier_selection=rec("experiments/e10c_selection.csv"),
                hier_test=rec("experiments/e10c_test.csv"),
                hier_paired=rec("experiments/e10c_paired.csv"),
            ),
        )
