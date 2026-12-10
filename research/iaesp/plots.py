"""Publication-style figures (matplotlib, static PNG for the report).

Color roles follow a validated categorical palette in fixed slot order; baselines
are drawn in neutral grays so the eye goes to the proposed models; diverging
heatmaps use blue<->red around a neutral gray midpoint.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # headless for the CLI; keep inline figures in notebooks
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MODEL_COLOR = {
    "B1 Logit-Ratios": "#d0d0d0",
    "B2 GBDT-Raw+Lags": "#a8a8a8",
    "B3 GBDT-IndNorm+Lags": "#808080",
    "B4 GBDT-Raw+IndNorm": "#4f4f4f",
    "M1 G-ESP (CAEP)": SLOTS[1],
    "M2 IA-ESP (CAEP)": SLOTS[2],
    "M3 IA-ESP-LR": SLOTS[0],
    "M4 Hybrid (B4+IA-ESP)": SLOTS[6],
}
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f9ff", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f19a9a", "#c42f30"])

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "font.size": 9.5,
        "axes.edgecolor": "#bdbdbd",
        "axes.labelcolor": TEXT2,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXT,
        "axes.titlelocation": "left",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "lines.linewidth": 2,
    }
)


def vn(x: float, d: int = 3) -> str:
    """Number with a decimal comma, as in the (Vietnamese) report."""
    return f"{x:.{d}f}".replace(".", ",")


def _comma(*axes, which: str = "xy"):
    """Tick labels with a decimal comma."""

    def fmt(v, _):
        if float(v).is_integer() and abs(v) >= 1000:
            return f"{v:,.0f}".replace(",", ".")
        return f"{v:g}".replace(".", ",")

    f = FuncFormatter(fmt)
    for ax in axes:
        if "x" in which:
            ax.xaxis.set_major_formatter(f)
        if "y" in which:
            ax.yaxis.set_major_formatter(f)


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def industry_levels(panel: pd.DataFrame, path: Path):
    cols = [
        ("leverage", "Đòn bẩy (nợ / tài sản)"),
        ("current_ratio", "Thanh toán hiện hành"),
        ("inventory_days", "Số ngày tồn kho (thang log)"),
    ]
    inds = sorted(panel["industry"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (c, label) in zip(axes, cols, strict=True):
        data = [panel.loc[panel["industry"] == i, c].dropna() for i in inds]
        bp = ax.boxplot(
            data,
            orientation="horizontal",
            widths=0.55,
            showfliers=False,
            patch_artist=True,
            medianprops=dict(color=TEXT, lw=1.5),
            whiskerprops=dict(color=TEXT2),
            capprops=dict(color=TEXT2),
            boxprops=dict(edgecolor="white"),
        )
        for b in bp["boxes"]:
            b.set_facecolor(SLOTS[0])
            b.set_alpha(0.85)
        ax.set_yticks(range(1, len(inds) + 1), inds if ax is axes[0] else [""] * len(inds))
        ax.set_title(label, fontsize=10)
        if c == "inventory_days":
            ax.set_xscale("log")
        ax.grid(axis="y", visible=False)
    fig.suptitle(
        "Cùng một tỷ số, mỗi ngành một mức bình thường khác nhau",
        x=0.01,
        ha="left",
        fontweight="bold",
        color=TEXT,
    )
    _save(fig, path)


def distress_heatmap(panel: pd.DataFrame, path: Path):
    t = panel.pivot_table(index="industry", columns="year", values="distress", aggfunc="mean") * 100
    fig, ax = plt.subplots(figsize=(11, 3.2))
    im = ax.imshow(t.to_numpy(), cmap=SEQ, aspect="auto")
    ax.set_xticks(range(t.shape[1]), t.columns, rotation=90)
    ax.set_yticks(range(t.shape[0]), t.index)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label("tỉ lệ nộp đơn (%)")
    cb.outline.set_visible(False)
    ax.set_title("Tỉ lệ nộp đơn phá sản theo ngành và năm (% doanh nghiệp)")
    _save(fig, path)


def esp_heatmap(miner, path: Path, per_industry: int = 4):
    """log2 growth rate of each industry's top ESPs, across all industries."""
    esps, st, groups = miner.esps, miner.stats, miner.groups
    pids, labels = [], []
    for g in groups:
        top = esps[(esps["stratum"] == g) & (esps["n_elements"] >= 2)].head(per_industry)
        for r in top.itertuples():
            if r.pid not in pids:
                pids.append(r.pid)
                labels.append(f"{r.pattern.replace('->', '→')}   [{g}]")
    M = np.log2(st["gr"][pids][:, : len(groups)])
    sig = st["qval"][pids][:, : len(groups)] <= 0.05
    fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(pids) + 1.4))
    v = np.nanmax(np.abs(M))
    im = ax.imshow(M, cmap=DIV, vmin=-v, vmax=v, aspect="auto")
    for i, j in zip(*np.nonzero(sig), strict=True):
        ax.text(j, i, "•", ha="center", va="center", color=TEXT, fontsize=9)
    ax.set_xticks(range(len(groups)), groups, rotation=30, ha="right")
    ax.set_yticks(range(len(pids)), labels, fontsize=8)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label("log2 GR")
    cb.outline.set_visible(False)
    ax.set_title("ESP mạnh nhất của mỗi ngành, đo ở cả 10 ngành  (• = có ý nghĩa ở FDR 5%)")
    _save(fig, path)


def roc_pr(y, preds: dict, path: Path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    for name, p in preds.items():
        c = MODEL_COLOR.get(name, TEXT2)
        lw = 1.4 if name.startswith("B") else 2.0
        fpr, tpr, _ = roc_curve(y, p)
        a1.plot(fpr, tpr, color=c, lw=lw, label=name)
        pr, rc, _ = precision_recall_curve(y, p)
        a2.plot(rc, pr, color=c, lw=lw, label=name)
    a1.plot([0, 1], [0, 1], ls="--", color="#bdbdbd", lw=1)
    a2.axhline(y.mean(), ls="--", color="#bdbdbd", lw=1)
    a2.text(0.5, y.mean(), f"tỉ lệ nền {vn(y.mean())}", va="bottom", ha="center", color=TEXT2, fontsize=8)
    a1.set(xlabel="Tỉ lệ dương tính giả", ylabel="Tỉ lệ dương tính thật")
    a1.set_title("ROC (tập test 2014–2017)")
    a2.set(xlabel="Recall (độ phủ)", ylabel="Precision (độ chính xác)")
    a2.set_title("Precision–recall (tập test 2014–2017)")
    _comma(a1, a2)
    a2.legend(loc="upper right", fontsize=8)
    _save(fig, path)


def metric_ci(table: pd.DataFrame, ci: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.45 * len(table) + 1.2), sharey=True)
    order = table.sort_values("PR-AUC")["model"].tolist()
    for ax, (m, lo, hi) in zip(axes, [("ROC-AUC", "auc_lo", "auc_hi"), ("PR-AUC", "ap_lo", "ap_hi")], strict=True):
        for i, name in enumerate(order):
            v = table.set_index("model").loc[name, m]
            c = MODEL_COLOR.get(name, TEXT2)
            ax.plot([ci.loc[name, lo], ci.loc[name, hi]], [i, i], color=c, lw=2.5, solid_capstyle="round")
            ax.plot(v, i, "o", ms=8, color=c, mec="white", mew=2)
            ax.text(ci.loc[name, hi], i, f"  {vn(v)}", va="center", color=TEXT, fontsize=8.5)
        ax.set_yticks(range(len(order)), order)
        ax.set_title(f"{m}, CI 95% bootstrap theo doanh nghiệp")
        _comma(ax, which="x")
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.15)
    _save(fig, path)


def lead_time(df: pd.DataFrame, path: Path, models: list[str]):
    d = df[(df["years_before"] > 0) & df["model"].isin(models)]
    ks = sorted(d["years_before"].unique())
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        v = d[d["model"] == m].set_index("years_before").reindex(ks)["detection_rate"]
        x = np.arange(len(ks)) + (i - (len(models) - 1) / 2) * w
        ax.bar(x, v, width=w * 0.92, color=MODEL_COLOR.get(m, TEXT2), label=m)
    fa = df[(df["years_before"] == 0) & df["model"].isin(models)]["detection_rate"].mean()
    ax.set_xticks(range(len(ks)), [f"trước {k} năm" for k in ks])
    ax.set_ylabel("tỉ lệ cửa sổ dương được cảnh báo")
    _comma(ax, which="y")
    ax.set_ylim(0, 1)
    ax.set_title(f"Cảnh báo sớm ở tỉ lệ báo động giả khoảng {fa:.0%} (ngưỡng đặt trên validation)")
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    ax.grid(axis="x", visible=False)
    _save(fig, path)


ABLATION_VI = {
    "Full IA-ESP-LR": "Đầy đủ (M3)",
    "- industry-relative symbols": "− ký hiệu theo ngành",
    "- per-industry mining": "− khai phá riêng từng ngành",
    "- Bayesian shrinkage": "− co Bayes (shrinkage)",
    "- FDR control": "− kiểm soát FDR",
    "- productivity pruning": "− lọc productive",
    "- sequence order (itemsets)": "− thứ tự thời gian",
}


def ablation(df: pd.DataFrame, path: Path):
    d = df.sort_values("PR-AUC")
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(d) + 1))
    full = d["variant"].str.startswith("Full")
    names = d["variant"].map(lambda v: ABLATION_VI.get(v, v))
    ax.barh(names, d["PR-AUC"], color=np.where(full, SLOTS[0], "#b8b8b8"), height=0.6)
    for i, v in enumerate(d["PR-AUC"]):
        ax.text(v, i, f" {vn(v)}", va="center", fontsize=8.5, color=TEXT)
    ax.set_xlabel("PR-AUC trên test (M3 IA-ESP-LR)")
    ax.set_title("Ablation: bỏ từng thành phần")
    _comma(ax, which="x")
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.12)
    _save(fig, path)


def specificity(miner, path: Path):
    e = miner.esps[miner.esps["stratum"] != "ALL"].copy()
    gr_all = miner.stats["gr"][e["pid"].to_numpy(), -1]
    e["log_all"], e["log_ind"] = np.log2(gr_all), np.log2(e["gr"])
    fig, ax = plt.subplots(figsize=(6.2, 5))
    for t, c in [("industry-specific", SLOTS[0]), ("shared", SLOTS[1]), ("universal", SLOTS[2])]:
        d = e[e["type"] == t]
        ax.scatter(d["log_all"], d["log_ind"], s=10, color=c, alpha=0.55, lw=0, label=f"{t} ({len(d)})")
    lim = [min(e["log_all"].min(), e["log_ind"].min()), max(e["log_all"].max(), e["log_ind"].max())]
    ax.plot(lim, lim, ls="--", color="#bdbdbd", lw=1)
    ax.set(xlabel="log2 GR khi gộp mọi ngành", ylabel="log2 GR trong ngành")
    ax.set_title("ESP của ngành mạnh hơn hẳn trong ngành so với khi gộp")
    ax.legend(fontsize=8, markerscale=2)
    _save(fig, path)


def case_study(
    firm_panel: pd.DataFrame, firm_scores: pd.DataFrame, events: list[str], threshold: float, path: Path, title: str
):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, gridspec_kw=dict(height_ratios=[1.1, 1]))
    a1.plot(firm_scores["t"], firm_scores["p"], "-o", color=SLOTS[0], ms=6, mec="white", mew=1.5)
    if "y" in firm_scores:
        pos = firm_scores[firm_scores["y"] == 1]
        a1.plot(
            pos["t"], pos["p"], "o", color="#dc3c3d", ms=9, mec="white", mew=1.5, label="cửa sổ dương (nộp đơn ≤ 2 năm)"
        )
        a1.legend(loc="upper left", fontsize=8)
    a1.axhline(threshold, ls="--", color="#dc3c3d", lw=1.2)
    a1.text(firm_scores["t"].min(), threshold, " ngưỡng cảnh báo", va="bottom", color="#dc3c3d", fontsize=8)
    dy = firm_panel.loc[firm_panel["distress"] == 1, "year"]
    for ax in (a1, a2):
        for d in dy:
            ax.axvline(d, color=TEXT, lw=1)
    if len(dy):
        a1.text(dy.iloc[0], a1.get_ylim()[1], " nộp đơn", va="top", fontsize=8, color=TEXT)
    a1.set_ylabel("xác suất nộp đơn ≤ 2 năm")
    _comma(a1, which="y")
    a1.set_title(title)
    yrs = firm_panel["year"].to_numpy()
    for i, ev in enumerate(events):
        hits = firm_panel[ev].to_numpy(bool)
        a2.scatter(yrs[hits], np.full(hits.sum(), i), s=60, color=SLOTS[1], zorder=3)
    a2.set_yticks(range(len(events)), events)
    a2.set_ylim(-0.6, len(events) - 0.4)
    a2.xaxis.set_major_locator(MaxNLocator(integer=True))
    a2.set_xlabel("năm quan sát")
    a2.set_title("Sự kiện ký hiệu hóa (so với ngành) của doanh nghiệp", fontsize=10)
    _save(fig, path)


# ---------------------------------------------------------------- follow-up experiments
def per_industry(df: pd.DataFrame, path: Path):
    d = df.sort_values("train_failures")
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    y = np.arange(len(d))
    ax.axvline(0, color=TEXT2, lw=1)
    ax.hlines(y, d["lo"], d["hi"], color=SLOTS[0], lw=2)
    ax.plot(d["diff"], y, "o", color=SLOTS[0], ms=7, mec="white", mew=1.5)
    ax.set_yticks(y, [f"{g}  ({n})" for g, n in zip(d["industry"], d["train_failures"], strict=True)])
    ax.set_xlabel("Δ PR-AUC trên test: khai phá theo ngành − khai phá gộp (CI 95%)")
    _comma(ax, which="x")
    rho, p = df.attrs.get("spearman", (np.nan, np.nan))
    ax.set_title(f"Theo từng ngành (số cửa sổ dương trong train)   Spearman ρ = {vn(rho, 2)}, p = {vn(p, 2)}")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def replication(summary: pd.DataFrame, path: Path):
    d = summary.copy()
    d["label"] = (
        d["family"].str.replace(" mining", "").str.replace(", global symbols", " (global symbols)") + "\n" + d["group"]
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, col, title in (
        (axes[0], "direction_replicates", "Tỉ lệ ESP có GR > 1 trên test"),
        (axes[1], "significant_q05", "Tỉ lệ ESP còn có ý nghĩa trên test (q < 0,05)"),
    ):
        ax.barh(range(len(d)), d[col], color=[SLOTS[1] if "pooled" in g else SLOTS[0] for g in d["group"]], height=0.6)
        for i, v in enumerate(d[col]):
            ax.text(v, i, f" {v:.0%}", va="center", fontsize=8.5, color=TEXT)
        ax.set_yticks(range(len(d)), d["label"], fontsize=8)
        ax.set_xlim(0, 1.12)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[1].set_yticklabels([])
    _save(fig, path)


def learning_curve(df: pd.DataFrame, path: Path, ia: str, pooled: str):
    g = (
        df.groupby("frac")
        .agg(
            n=("train_failures", "mean"),
            ia=(ia, "mean"),
            ia_sd=(ia, "std"),
            pool=(pooled, "mean"),
            pool_sd=(pooled, "std"),
        )
        .fillna(0)
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for col, sd, c, lab in (
        ("pool", "pool_sd", SLOTS[1], "khai phá gộp"),
        ("ia", "ia_sd", SLOTS[0], "khai phá theo ngành"),
    ):
        ax.plot(g["n"], g[col], "-o", color=c, label=lab, ms=6, mec="white", mew=1.2)
        ax.fill_between(g["n"], g[col] - g[sd], g[col] + g[sd], color=c, alpha=0.15, lw=0)
    ax.set_xlabel("số cửa sổ dương trong train (lấy mẫu con theo doanh nghiệp)")
    ax.set_ylabel("PR-AUC trên test (ESP-LR)")
    ax.set_title("Đường học: thêm dữ liệu, khai phá theo ngành có đuổi kịp?")
    _comma(ax, which="y")
    ax.legend()
    _save(fig, path)


def partitions(df: pd.DataFrame, path: Path):
    """E3: PR-AUC of the real industries, no partition, and the random partitions (as a histogram)."""
    rnd = df.loc[df["partition"].str.startswith("random"), "pr_auc"].to_numpy()
    real = float(df.loc[df["partition"] == "real industries", "pr_auc"].iloc[0])
    pooled = float(df.loc[df["partition"].str.startswith("none"), "pr_auc"].iloc[0])
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    bins = np.arange(np.floor(rnd.min() * 200) / 200, max(rnd.max(), real) + 0.0025, 0.0025)
    ax.hist(rnd, bins=bins, color="#a8a8a8", edgecolor="white", lw=0.6, label=f"{len(rnd)} lần chia ngẫu nhiên")
    for x, c, lab in ((real, SLOTS[0], "10 ngành thật"), (pooled, SLOTS[1], "không chia (khai phá gộp)")):
        ax.axvline(x, color=c, lw=2.2, label=f"{lab}: {vn(x)}")
    ax.set_xlabel("PR-AUC trên test (ESP-LR)")
    ax.set_ylabel("số lần chia")
    ax.set_title("Tầng khai phá: ngành thật so với nhóm ngẫu nhiên cùng kích thước")
    ax.legend(loc="upper center", fontsize=8.5)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    _comma(ax, which="x")
    ax.grid(axis="x", visible=False)
    _save(fig, path)


def scalability(ms: pd.DataFrame, size: pd.DataFrame, length: pd.DataFrame, path: Path):
    """E7: runtime and pattern count of the miner against min_sup, data size and max length."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    ms = ms.dropna(subset=["seconds"])
    ax = axes[0]
    ax.plot(ms["min_sup"], ms["seconds"], "-o", color=SLOTS[0], ms=6, mec="white", mew=1.2)
    ax.set_xlabel("min_sup (tỉ lệ chuỗi phá sản)")
    _comma(ax, which="x")
    ax.set_ylabel("giây", color=TEXT2)
    ax.invert_xaxis()
    for x, s, p in zip(ms["min_sup"], ms["seconds"], ms["patterns"], strict=True):
        ax.annotate(
            f"{int(p):,}".replace(",", "."),
            (x, s),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8,
            color=TEXT2,
        )
    ax.set_title("min_sup thấp: nhiều mẫu hơn")
    g = (
        size.groupby("fraction")
        .agg(sequences=("sequences", "mean"), mean=("seconds", "mean"), std=("seconds", "std"))
        .fillna(0)
        .reset_index()
    )
    ax = axes[1]
    ax.errorbar(
        g["sequences"], g["mean"], yerr=g["std"], fmt="-o", color=SLOTS[0], ms=6, mec="white", mew=1.2, capsize=3
    )
    ax.set_xlabel("số chuỗi train (trung bình qua các lần lấy mẫu)")
    _comma(ax, which="x")
    ax.set_ylabel("giây", color=TEXT2)
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=0)
    ax.set_title("Thời gian theo kích thước dữ liệu")
    length = length.dropna(subset=["seconds"])
    ax = axes[2]
    ax.bar(length["max_items"], length["patterns"], color=SLOTS[0], width=0.6)
    for x, p, s in zip(length["max_items"], length["patterns"], length["seconds"], strict=True):
        ax.text(
            x, p, f"{int(p):,}".replace(",", ".") + f"\n{vn(s, 1)} s", ha="center", va="bottom", fontsize=8, color=TEXT
        )
    ax.set_xlabel("số item tối đa của mẫu")
    ax.set_ylabel("số mẫu phổ biến", color=TEXT2)
    _comma(ax, which="y")
    ax.margins(y=0.2)
    ax.grid(axis="x", visible=False)
    ax.set_title("Số mẫu theo độ dài tối đa")
    fig.tight_layout()
    _save(fig, path)
