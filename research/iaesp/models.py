"""Early-warning models: IA-ESP scorers and the baselines they are compared with.

All models share one interface:  fit(train: Windows, panel) ; predict(ws: Windows, panel) -> prob.

  B1 Logit-Ratios      logistic regression on the current year's raw ratios (Altman/Ohlson style)
  B2 GBDT-Raw+Lags     gradient boosting on raw ratios at t, t-1, t-2 + industry code
  B3 GBDT-IndNorm+Lags gradient boosting on industry-year robust z-scores at t, t-1, t-2 and changes
  B4 GBDT-Raw+IndNorm  gradient boosting on both feature sets (= M4 without the ESP features)
  M1 G-ESP (CAEP)      emerging sequential patterns, industry-agnostic symbols + mining
  M2 IA-ESP (CAEP)     industry-aware symbols + per-industry ESPs, CAEP aggregation
  M3 IA-ESP-LR         sparse industry x pattern indicators -> regularized logistic regression
  M4 Hybrid            B4 features + IA-ESP indicators + IA-ESP score -> gradient boosting
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import Config
from .contrast import contrast, esp_table
from .miner import PatternBudgetExceeded, match, mine
from .sequences import Windows


# ---------------------------------------------------------------- raw features
def raw_features(ws: Windows, panel: pd.DataFrame, cols: list[str], lags: int = 3, prefix="") -> pd.DataFrame:
    W = ws.rows.shape[1]
    vals = panel[cols].to_numpy(float)
    out = {}
    for L in range(min(lags, W)):
        r = ws.rows[:, W - 1 - L]
        v = np.where((r >= 0)[:, None], vals[np.maximum(r, 0)], np.nan)
        for j, c in enumerate(cols):
            out[f"{prefix}{c}_l{L}"] = v[:, j]
    df = pd.DataFrame(out)
    if lags > 1:
        for c in cols:
            df[f"{prefix}{c}_chg1"] = df[f"{prefix}{c}_l0"] - df[f"{prefix}{c}_l1"]
    return df


class LogitRatios:
    name = "B1 Logit-Ratios"

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.m = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)
        )

    def _X(self, ws, panel):
        return raw_features(ws, panel, self.cfg.ratios, lags=1)

    def fit(self, ws, panel):
        self.m.fit(self._X(ws, panel), ws.meta["y"])
        return self

    def predict(self, ws, panel):
        return self.m.predict_proba(self._X(ws, panel))[:, 1]


def _gbdt(cfg, X):
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=cfg.seed,
        categorical_features=[X.columns.get_loc("industry")],
    )


class GBDT:
    NAMES = {"raw": "B2 GBDT-Raw+Lags", "norm": "B3 GBDT-IndNorm+Lags", "both": "B4 GBDT-Raw+IndNorm"}

    def __init__(self, cfg: Config, mode: str):
        self.cfg, self.mode, self.name = cfg, mode, self.NAMES[mode]

    def _X(self, ws, panel):
        cols = []
        if self.mode in ("raw", "both"):
            cols += list(self.cfg.ratios)
        if self.mode in ("norm", "both"):
            cols += [f"z_{r}" for r in self.cfg.ratios]
        X = raw_features(ws, panel, cols, lags=3)
        X["industry"] = ws.meta["industry"].astype("category").cat.set_categories(self.inds).cat.codes
        return X

    def fit(self, ws, panel):
        self.inds = sorted(ws.meta["industry"].unique())
        X = self._X(ws, panel)
        self.m = _gbdt(self.cfg, X).fit(X, ws.meta["y"])
        return self

    def predict(self, ws, panel):
        return self.m.predict_proba(self._X(ws, panel))[:, 1]


# ---------------------------------------------------------------- ESP models
class ESPMiner:
    """Mines ESPs on training windows and turns them into features / CAEP scores."""

    def __init__(
        self, cfg: Config, industry_aware: bool, shrink: bool = True, fdr: bool = True, productive: bool = True
    ):
        self.cfg, self.ia = cfg, industry_aware
        self.shrink, self.fdr, self.productive = shrink, fdr, productive

    def fit(self, ws: Windows, res=None):
        """res: reuse a previous MiningResult on the same windows (only post-mining params change)."""
        cfg = self.cfg
        y = ws.meta["y"].to_numpy()
        if self.ia:
            self.groups = sorted(ws.meta["industry"].unique())
            gcode = ws.meta["industry"].map({g: i for i, g in enumerate(self.groups)}).to_numpy()
        else:
            self.groups, gcode = [], np.zeros(len(y), int)
        self.min_sup_used = cfg.min_sup
        while res is None:
            try:
                res = mine(
                    ws.X, y, gcode, self.groups, ws.vocab, self.min_sup_used, cfg.min_count, cfg.max_items, cfg.max_gap
                )
            except PatternBudgetExceeded as e:  # combinatorial explosion -> raise min_sup
                print(f"[mine] {e}; retrying with min_sup={self.min_sup_used * 1.5:.3f}")
                self.min_sup_used *= 1.5
        self.res = res
        st = contrast(
            self.res, cfg.shrink_m if self.shrink else 0.0, cfg.productive_margin if self.productive else -1.0
        )
        if not self.fdr:
            st["qval"] = np.zeros_like(st["qval"])
        if not self.productive:
            st["productive"][:] = True
        self.stats = st
        self.esps = esp_table(self.res, st, cfg.min_gr, cfg.alpha_fdr, self.min_sup_used)
        # selection: top-k by strength for each industry (IA) or for ALL (global)
        strata = self.groups if self.ia else ["ALL"]
        sel = self.esps[self.esps["stratum"].isin(strata)].groupby("stratum", group_keys=False).head(cfg.top_k)
        if self.ia:  # universal patterns are also available to every industry
            uni = self.esps[(self.esps["stratum"] == "ALL") & (self.esps["type"] == "universal")].head(cfg.top_k)
            sel = pd.concat([sel, uni])
        self.selected = sel.reset_index(drop=True)
        self.pids = sorted(self.selected["pid"].unique())
        self.col_of = {p: i for i, p in enumerate(self.pids)}
        # CAEP base score = median raw score of training positives per stratum
        S = self._raw_scores(ws)
        pos = y == 1
        self.base = {}
        for g in strata:
            m = pos & (self._stratum_of(ws) == g)
            self.base[g] = max(np.median(S[m]) if m.any() else 0, 1e-6)
        self.base_all = max(np.median(S[pos]) if pos.any() else 0, 1e-6)
        return self

    def _stratum_of(self, ws):
        return ws.meta["industry"].to_numpy() if self.ia else np.full(len(ws.meta), "ALL")

    def match_matrix(self, ws):
        pats = [self.res.patterns[p] for p in self.pids]
        return match(pats, ws.X, self.cfg.max_gap)

    def _raw_scores(self, ws, M=None):
        M = self.match_matrix(ws) if M is None else M
        strat = self._stratum_of(ws)
        S = np.zeros(len(strat))
        for r in self.selected.itertuples():
            active = (strat == r.stratum) | (r.stratum == "ALL")
            S += np.where(active & M[:, self.col_of[r.pid]], r.strength, 0.0)
        return S

    def caep_score(self, ws, M=None):
        S = self._raw_scores(ws, M)
        strat = self._stratum_of(ws)
        base = np.array([self.base.get(g, self.base_all) for g in strat])
        return S / base

    def features(self, ws, M=None):
        """Industry-gated pattern indicators: column (P, g) fires only for firms in industry g."""
        M = self.match_matrix(ws) if M is None else M
        strat = self._stratum_of(ws)
        cols, names = [], []
        for r in self.selected.itertuples():
            gate = np.ones(len(strat), bool) if r.stratum == "ALL" else (strat == r.stratum)
            cols.append(M[:, self.col_of[r.pid]] & gate)
            names.append(f"[{r.stratum}] {r.pattern}")
        F = np.column_stack(cols) if cols else np.zeros((len(strat), 0), bool)
        return F.astype(np.float32), names


class CAEPModel:
    def __init__(self, cfg: Config, industry_aware: bool, name: str | None = None, **kw):
        self.cfg = cfg
        self.miner = ESPMiner(cfg, industry_aware, **kw)
        self.name = name or ("M2 IA-ESP (CAEP)" if industry_aware else "M1 G-ESP (CAEP)")

    def _X(self, ws):
        s = np.log1p(self.miner.caep_score(ws))
        D = pd.get_dummies(ws.meta["industry"]).reindex(columns=self.inds, fill_value=0).to_numpy(float)
        return np.column_stack([s, D])

    def fit(self, ws, panel=None):
        self.miner.fit(ws)
        self.inds = sorted(ws.meta["industry"].unique())
        return self.fit_head(ws)

    def fit_head(self, ws):
        """Fit only the calibration layer (miner already fitted)."""
        self.lr = LogisticRegression(C=1.0, max_iter=2000).fit(self._X(ws), ws.meta["y"])
        return self

    def predict(self, ws, panel=None):
        return self.lr.predict_proba(self._X(ws))[:, 1]


class ESPLogit:
    def __init__(self, cfg: Config, miner: ESPMiner, name="M3 IA-ESP-LR"):
        self.cfg, self.miner, self.name = cfg, miner, name

    def _X(self, ws):
        F, self.feature_names = self.miner.features(ws)
        D = pd.get_dummies(ws.meta["industry"]).reindex(columns=self.inds, fill_value=0).to_numpy(float)
        return np.column_stack([F, D])

    def fit(self, ws, panel=None):
        self.inds = sorted(ws.meta["industry"].unique())
        self.lr = LogisticRegression(C=0.3, max_iter=5000).fit(self._X(ws), ws.meta["y"])
        return self

    def predict(self, ws, panel=None):
        return self.lr.predict_proba(self._X(ws))[:, 1]

    def coefficients(self) -> pd.DataFrame:
        names = self.feature_names + [f"industry={i}" for i in self.inds]
        return (
            pd.DataFrame({"feature": names, "coef": self.lr.coef_[0]})
            .sort_values("coef", ascending=False)
            .reset_index(drop=True)
        )


class Hybrid:
    name = "M4 Hybrid (B4+IA-ESP)"

    def __init__(self, cfg: Config, miner: ESPMiner):
        self.cfg, self.miner = cfg, miner
        self.gb = GBDT(cfg, mode="both")

    def _X(self, ws, panel):
        X = self.gb._X(ws, panel)
        F, names = self.miner.features(ws)
        E = pd.DataFrame(F, columns=[f"esp{i}" for i in range(F.shape[1])], index=X.index)
        X = pd.concat([X, E], axis=1)
        X["caep"] = np.log1p(self.miner.caep_score(ws))
        return X

    def fit(self, ws, panel):
        self.gb.inds = sorted(ws.meta["industry"].unique())
        X = self._X(ws, panel)
        self.m = _gbdt(self.cfg, X).fit(X, ws.meta["y"])
        return self

    def predict(self, ws, panel):
        return self.m.predict_proba(self._X(ws, panel))[:, 1]
