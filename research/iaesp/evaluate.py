"""Evaluation: ranking metrics, firm-clustered bootstrap CIs, paired tests,
and early-warning lead time."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def metrics(y: np.ndarray, p: np.ndarray, top: float = 0.05) -> dict:
    fpr, tpr, _ = roc_curve(y, p)
    k = max(1, int(round(top * len(p))))
    idx = np.argsort(-p)[:k]
    return {
        "ROC-AUC": roc_auc_score(y, p),
        "PR-AUC": average_precision_score(y, p),
        "KS": float(np.max(tpr - fpr)),
        "Brier": brier_score_loss(y, p),
        "Recall@5%": y[idx].sum() / max(y.sum(), 1),
        "Precision@5%": y[idx].mean(),
        "Lift@5%": y[idx].mean() / max(y.mean(), 1e-12),
    }


def bootstrap(meta: pd.DataFrame, preds: dict[str, np.ndarray], ref: str, n_boot: int, seed: int):
    """Firm-clustered bootstrap: resample firms (not rows) because windows of the same
    firm are correlated.  Returns CI table and paired AUC / PR-AUC differences vs `ref`."""
    rng = np.random.default_rng(seed)
    y = meta["y"].to_numpy()
    firms = meta["firm_id"].to_numpy()
    uniq, inv = np.unique(firms, return_inverse=True)
    members = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    recs = []
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[i] for i in pick])
        if y[idx].sum() == 0:
            continue
        for name, p in preds.items():
            recs.append((b, name, roc_auc_score(y[idx], p[idx]), average_precision_score(y[idx], p[idx])))
    B = pd.DataFrame(recs, columns=["b", "model", "auc", "ap"])
    ci = B.groupby("model").agg(
        auc_lo=("auc", lambda s: s.quantile(0.025)),
        auc_hi=("auc", lambda s: s.quantile(0.975)),
        ap_lo=("ap", lambda s: s.quantile(0.025)),
        ap_hi=("ap", lambda s: s.quantile(0.975)),
    )
    wide_auc = B.pivot(index="b", columns="model", values="auc")
    wide_ap = B.pivot(index="b", columns="model", values="ap")
    diffs = []
    for name in preds:
        if name == ref:
            continue
        for metric, wide in (("ROC-AUC", wide_auc), ("PR-AUC", wide_ap)):
            d = wide[ref] - wide[name]
            diffs.append(
                dict(
                    reference=ref,
                    versus=name,
                    metric=metric,
                    mean_diff=d.mean(),
                    lo=d.quantile(0.025),
                    hi=d.quantile(0.975),
                    p_one_sided=float((d <= 0).mean()),
                )
            )
    return ci, pd.DataFrame(diffs)


def lead_time(
    meta: pd.DataFrame, preds: dict[str, np.ndarray], thresholds: dict[str, float], max_lead: int = 3
) -> pd.DataFrame:
    """Share of eventually-distressed firms flagged k years before distress (k=1..max_lead)."""
    recs = []
    for name, p in preds.items():
        alarm = p >= thresholds[name]
        for k in range(1, max_lead + 1):
            m = (meta["ytd"] == k).to_numpy()
            if m.any():
                recs.append(dict(model=name, years_before=k, detection_rate=alarm[m].mean(), n=int(m.sum())))
        # false alarm rate on never-distressed windows
        neg = meta["ytd"].isna().to_numpy()
        recs.append(dict(model=name, years_before=0, detection_rate=alarm[neg].mean(), n=int(neg.sum())))
    df = pd.DataFrame(recs)
    df["what"] = np.where(df["years_before"] == 0, "false-alarm rate (healthy firms)", "detection rate")
    return df
