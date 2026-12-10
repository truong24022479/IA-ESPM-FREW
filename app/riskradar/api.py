"""REST API + single-page app for the IA-ESP early-warning system.

    iaesp serve                        # http://127.0.0.1:8000  (OpenAPI docs at /docs)

All data is read once from the directory written by `iaesp run`.
"""

from __future__ import annotations

import json
import math
import os
from functools import cached_property
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from iaesp.config import OUT_DIR, RATIOS
from iaesp.pipeline import DEPLOYED, SERVED_MODELS, load_bundle

from . import lab
from .scoring import ScoringError, score_firm

STATIC = Path(__file__).resolve().parent / "static"
DEFAULT_MODEL = DEPLOYED
RISK_BINS = [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0001]


def _clean(obj):
    """JSON-safe: NaN/inf -> None, numpy scalars -> python."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def _records(df: pd.DataFrame) -> list[dict]:
    return _clean(df.to_dict("records"))


def _complete_years(pred: pd.DataFrame) -> list[int]:
    """Observation years whose labels are not right-censored. In the last `horizon` years only
    firms that already failed have a known outcome, so a watchlist there would be biased."""
    n = pred.groupby("t").size()
    return sorted(int(t) for t, c in n.items() if c >= 0.5 * n.median())


class Store:
    """Lazy, cached access to the pipeline outputs."""

    def __init__(self, out: Path):
        self.out = out
        if not (out / "results.json").exists():
            raise FileNotFoundError(f"{out}/results.json not found - run `iaesp run` first")

    def csv(self, name: str, **kw) -> pd.DataFrame | None:
        p = self.out / name
        return pd.read_csv(p, **kw) if p.exists() else None

    @cached_property
    def results(self) -> dict:
        return json.loads((self.out / "results.json").read_text(encoding="utf-8"))

    @cached_property
    def esp(self) -> pd.DataFrame:
        return self.csv("esp_industry_aware.csv")

    @cached_property
    def selected(self) -> pd.DataFrame:
        return self.csv("esp_selected.csv")

    @cached_property
    def pred(self) -> pd.DataFrame:
        df = self.csv("predictions.csv.gz")
        df["firm_id"] = df["firm_id"].astype(str)
        return df

    @cached_property
    def panel(self) -> pd.DataFrame:
        df = self.csv("panel.csv.gz")
        df["firm_id"] = df["firm_id"].astype(str)
        return df

    @cached_property
    def bundle(self) -> dict:
        return load_bundle(self.out)


# ------------------------------------------------------------------ request/response models
class YearRatios(BaseModel):
    year: int = Field(..., ge=1900, le=2100)
    ratios: dict[str, float | None] = Field(..., description="keys among GET /api/ratios")


class ScoreRequest(BaseModel):
    industry: str
    history: list[YearRatios] = Field(..., min_length=1, max_length=10)

    model_config = {
        "json_schema_extra": {
            "example": {
                "industry": "Other Manufacturing",
                "history": [
                    {
                        "year": 2016,
                        "ratios": {
                            "roa": 0.03,
                            "net_margin": 0.03,
                            "current_ratio": 1.9,
                            "leverage": 0.55,
                            "asset_turnover": 1.0,
                            "sales_growth": 0.04,
                            "receivable_days": 50,
                            "inventory_days": 60,
                            "retained_to_assets": 0.15,
                            "working_capital": 0.2,
                            "market_to_liab": 1.5,
                            "ebitda_to_liab": 0.2,
                        },
                    },
                    {
                        "year": 2017,
                        "ratios": {
                            "roa": 0.0,
                            "net_margin": 0.03,
                            "current_ratio": 1.9,
                            "leverage": 0.72,
                            "asset_turnover": 1.0,
                            "sales_growth": -0.05,
                            "receivable_days": 50,
                            "inventory_days": 60,
                            "retained_to_assets": -0.15,
                            "working_capital": 0.2,
                            "market_to_liab": 1.5,
                            "ebitda_to_liab": 0.2,
                        },
                    },
                    {
                        "year": 2018,
                        "ratios": {
                            "roa": -0.12,
                            "net_margin": -0.15,
                            "current_ratio": 1.9,
                            "leverage": 0.88,
                            "asset_turnover": 1.0,
                            "sales_growth": -0.12,
                            "receivable_days": 50,
                            "inventory_days": 60,
                            "retained_to_assets": -0.55,
                            "working_capital": 0.2,
                            "market_to_liab": 0.25,
                            "ebitda_to_liab": 0.0,
                        },
                    },
                ],
            }
        }
    }


def create_app(out_dir: str | None = None) -> FastAPI:
    out = Path(out_dir or os.environ.get("IAESP_OUT", OUT_DIR)).resolve()
    store = Store(out)
    app = FastAPI(
        title="IA-ESP Early Warning API",
        version="1.0.0",
        description="Industry-Aware Emerging Sequential Pattern Mining for Financial Risk Early Warning",
    )

    # ---------------------------------------------------------- meta
    @app.get("/api/health", tags=["meta"])
    def health():
        return {"status": "ok", "outputs": str(out)}

    @app.get("/api/summary", tags=["meta"])
    def summary():
        r = store.results
        t = store.csv("metrics_test.csv")
        return _clean(
            dict(
                config=r["config"],
                split=r["split"],
                mining=r["mining"],
                case=r.get("case"),
                runtime_min=r.get("runtime_min"),
                industries=sorted(store.pred["industry"].unique().tolist()),
                years=_complete_years(store.pred),
                served_models=[m for m in SERVED_MODELS if m in store.pred.columns],
                deployed=DEFAULT_MODEL,
                threshold=r["thresholds"][DEFAULT_MODEL],
                best_model=t.loc[t["PR-AUC"].idxmax(), "model"],
            )
        )

    # ---------------------------------------------------------- evaluation
    @app.get("/api/metrics", tags=["evaluation"])
    def metrics():
        test, ci = store.csv("metrics_test.csv"), store.csv("bootstrap_ci.csv", index_col=0)
        test = test.merge(ci, left_on="model", right_index=True, how="left")
        return {
            "test": _records(test),
            "valid": _records(store.csv("metrics_valid.csv")),
            "paired_tests": _records(store.csv("paired_tests.csv")),
        }

    @app.get("/api/lead-time", tags=["evaluation"])
    def lead_time():
        return _records(store.csv("lead_time.csv"))

    @app.get("/api/analysis", tags=["evaluation"])
    def analysis():
        def rec(name):
            df = store.csv(name)
            return None if df is None else _records(df)

        return {
            "ablation": rec("ablation.csv"),
            "selection": rec("selection_w_rho.csv"),
            "topk": rec("topk_tuning.csv"),
        }

    @app.get("/api/model", tags=["evaluation"])
    def model_card():
        """Held-out performance of the deployed model (the one the app scores with)."""
        t, ci, v = (
            store.csv("metrics_test.csv"),
            store.csv("bootstrap_ci.csv", index_col=0),
            store.csv("metrics_valid.csv"),
        )
        row = t[t["model"] == DEFAULT_MODEL].merge(ci, left_on="model", right_index=True, how="left")
        lead = store.csv("lead_time.csv")
        test_split = next(x for x in store.results["split"] if x["split"] == "test")
        return _clean(
            dict(
                name=DEFAULT_MODEL,
                test=_records(row)[0],
                valid_pr_auc=float(v.loc[v["model"] == DEFAULT_MODEL, "PR-AUC"].iloc[0]),
                valid_best_model=str(v.loc[v["PR-AUC"].idxmax(), "model"]),
                valid_best_pr_auc=float(v["PR-AUC"].max()),
                n_models=int(len(t)),
                rank_test=int(t["PR-AUC"].rank(ascending=False).loc[t["model"] == DEFAULT_MODEL].iloc[0]),
                lead=_records(lead[lead["model"] == DEFAULT_MODEL]),
                threshold=store.results["thresholds"][DEFAULT_MODEL],
                test_windows=test_split["windows"],
                test_positives=test_split["positives"],
                base_rate=test_split["rate"],
            )
        )

    @app.get("/api/dashboard", tags=["monitoring"])
    def dashboard(year: int | None = None):
        """Portfolio view for one observation year: alarms by industry, risk distribution, trend."""
        pred, m = store.pred, DEFAULT_MODEL
        thr = store.results["thresholds"][m]
        years = _complete_years(pred)
        year = year if year is not None else years[-1]
        d = pred[pred["t"] == year]
        if d.empty:
            raise HTTPException(404, f"no observations in {year}")
        alarm = d[m] >= thr
        by = (
            d.assign(alarm=alarm, hit=alarm & (d["y"] == 1))
            .groupby("industry")
            .agg(
                firms=("firm_id", "size"),
                alarms=("alarm", "sum"),
                distressed=("y", "sum"),
                caught=("hit", "sum"),
                median_risk=(m, "median"),
            )
            .reset_index()
            .sort_values("alarms", ascending=False)
        )
        cnt, _ = np.histogram(d[m], bins=RISK_BINS)
        trend = []
        for t in years:
            g = pred[pred["t"] == t]
            a = g[m] >= thr
            trend.append(
                dict(
                    year=t,
                    firms=int(len(g)),
                    alarms=int(a.sum()),
                    distressed=int(g["y"].sum()),
                    caught=int((a & (g["y"] == 1)).sum()),
                )
            )
        top = d.sort_values(m, ascending=False).head(8)
        return _clean(
            dict(
                year=year,
                threshold=thr,
                n_firms=int(len(d)),
                n_alarms=int(alarm.sum()),
                n_distressed=int(d["y"].sum()),
                n_caught=int((alarm & (d["y"] == 1)).sum()),
                by_industry=_records(by),
                risk_hist=[dict(lo=RISK_BINS[i], hi=min(1.0, RISK_BINS[i + 1]), n=int(c)) for i, c in enumerate(cnt)],
                trend=trend,
                top=[
                    dict(
                        firm_id=r["firm_id"],
                        industry=r["industry"],
                        risk=r[m],
                        alarm=r[m] >= thr,
                        distressed_within_h=int(r["y"]),
                    )
                    for r in top.to_dict("records")
                ],
            )
        )

    # ---------------------------------------------------------- patterns
    @app.get("/api/patterns", tags=["patterns"])
    def patterns(
        stratum: str = "ALL",
        type: str | None = None,
        min_gr: float = 1.0,
        multi_step: bool = False,
        q: str | None = None,
        sort: Literal["strength", "gr", "supp_pos", "q"] = "strength",
        limit: int = Query(100, le=2000),
        offset: int = 0,
    ):
        d = store.esp[store.esp["stratum"] == stratum]
        if type:
            d = d[d["type"] == type]
        d = d[d["gr"] >= min_gr]
        if multi_step:
            d = d[d["n_elements"] >= 2]
        if q:
            d = d[d["pattern"].str.contains(q, case=False, regex=False)]
        d = d.sort_values(sort, ascending=(sort == "q"))
        return {"total": int(len(d)), "items": _records(d.iloc[offset : offset + limit])}

    @app.get("/api/patterns/strata", tags=["patterns"])
    def strata():
        g = store.esp.groupby(["stratum", "type"]).size().unstack(fill_value=0)
        return _records(g.reset_index())

    # ---------------------------------------------------------- monitoring
    def _model(model: str) -> str:
        if model not in store.pred.columns:
            raise HTTPException(404, f"model '{model}' not served; choose from {list(SERVED_MODELS)}")
        return model

    @app.get("/api/watchlist", tags=["monitoring"])
    def watchlist(year: int, industry: str | None = None, model: str = DEFAULT_MODEL, limit: int = Query(50, le=1000)):
        model = _model(model)
        thr = store.results["thresholds"][model]
        d = store.pred[store.pred["t"] == year]
        if industry:
            d = d[d["industry"] == industry]
        d = d.sort_values(model, ascending=False)
        rows = []
        for r in d.head(limit).to_dict("records"):
            m = r["matched"]
            rows.append(
                dict(
                    firm_id=r["firm_id"],
                    industry=r["industry"],
                    risk=r[model],
                    alarm=r[model] >= thr,
                    distressed_within_h=int(r["y"]),
                    years_to_distress=None if pd.isna(r["ytd"]) else int(r["ytd"]),
                    n_patterns=0 if not isinstance(m, str) or not m else len(m.split(";")),
                )
            )
        return _clean(
            {
                "year": year,
                "model": model,
                "threshold": thr,
                "n_firms": int(len(d)),
                "n_alarms": int((d[model] >= thr).sum()),
                "items": rows,
            }
        )

    @app.get("/api/firms/{firm_id}", tags=["monitoring"])
    def firm(firm_id: str):
        hist = store.panel[store.panel["firm_id"] == firm_id].sort_values("year")
        if hist.empty:
            raise HTTPException(404, f"firm {firm_id} not found")
        pr = store.pred[store.pred["firm_id"] == firm_id].sort_values("t")
        served = [m for m in SERVED_MODELS if m in pr.columns]
        sel = store.selected.drop_duplicates("pid").set_index("pid")
        cols = ["stratum", "pattern", "gr", "supp_pos", "supp_neg", "type"]
        windows = []
        for r in pr.to_dict("records"):
            m = r["matched"]
            ids = [int(x) for x in m.split(";")] if isinstance(m, str) and m else []
            pats = sel.loc[sel.index.intersection(ids), cols].sort_values("gr", ascending=False)
            windows.append(
                dict(
                    t=int(r["t"]),
                    y=int(r["y"]),
                    split=r["split"],
                    risk={k: r[k] for k in served},
                    patterns=_records(pats),
                )
            )
        cfg = store.results["config"]
        vocab = [c for c in hist.columns if c.split("_")[-1] in ("lo", "hi", "dn", "up") and not c.startswith("d_")]
        years = [
            dict(
                year=int(r["year"]),
                distress=int(r["distress"]),
                ratios={k: r[k] for k in cfg["ratios"]},
                events=[v for v in vocab if r[v]],
            )
            for r in hist.to_dict("records")
        ]
        dyear = hist.loc[hist["distress"] == 1, "year"]
        return _clean(
            {
                "firm_id": firm_id,
                "industry": hist["industry"].iloc[0],
                "distress_year": int(dyear.iloc[0]) if len(dyear) else None,
                "thresholds": store.results["thresholds"],
                "years": years,
                "windows": windows,
            }
        )

    @app.get("/api/firms", tags=["monitoring"])
    def search_firms(q: str = "", limit: int = Query(20, le=200)):
        ids = store.panel.drop_duplicates("firm_id")[["firm_id", "industry"]]
        ids = ids[ids["firm_id"].str.startswith(q)] if q else ids
        return _records(ids.head(limit))

    # ---------------------------------------------------------- scoring
    @app.post("/api/score", tags=["scoring"])
    def score(req: ScoreRequest):
        try:
            res = score_firm(store.bundle, req.industry, [h.model_dump() for h in req.history])
        except ScoringError as e:
            raise HTTPException(422, str(e)) from e
        return _clean(res)

    @app.get("/api/ratios", tags=["scoring"])
    def ratios():
        cfg = store.results["config"]
        peers = store.panel
        med = peers.groupby("industry")[cfg["ratios"]].median()
        return _clean(
            {
                "ratios": [{"key": r, "code": RATIOS.get(r, r)} for r in cfg["ratios"]],
                "industry_medians": {i: med.loc[i].to_dict() for i in med.index},
            }
        )

    # ---------------------------------------------------------- Hành trình khai phá (research part)
    lab.register(app, store, _clean, _records)

    # ---------------------------------------------------------- files + SPA
    @app.get("/api/report", tags=["meta"], response_class=PlainTextResponse)
    def report_md():
        return (out / "REPORT.md").read_text(encoding="utf-8")

    @app.get("/api/figures", tags=["meta"])
    def figures():
        return sorted(p.name for p in (out / "figures").glob("*.png"))

    app.mount("/figures", StaticFiles(directory=out / "figures"), name="figures")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    return app
