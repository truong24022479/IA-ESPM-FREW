"""Write <out>/REPORT.md: every number in it is read from this run's results."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def md(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    def f(v):
        if isinstance(v, (float, np.floating)):
            return floatfmt.format(v)
        return str(v)

    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def write(out: Path, results, test, val, ci, diffs, lead, miner, coefs, abl, sens, tuning=None):
    cfg = results["config"]
    L = []
    a = L.append
    a("# Industry-Aware Emerging Sequential Pattern Mining for Financial Risk Early Warning")
    a("")
    a("*Báo cáo kết quả được sinh tự động bởi `iaesp run`. Mọi con số dưới đây đọc trực tiếp từ lần chạy này.*")
    a("")
    names = {
        "us": "doanh nghiệp niêm yết Mỹ (NYSE + NASDAQ) 1999–2018, nộp đơn phá sản Chapter 7/11 (Lombardo et al., 2022)"
    }
    src = names.get(cfg.get("dataset"), f"`{cfg['data_path']}`")
    a(
        f"**Dữ liệu:** {src}. **Cửa sổ** W = {cfg['window']} năm, **chân trời cảnh báo** h = {cfg['horizon']} năm, "
        f"**chia theo thời gian:** train ≤ {cfg['train_end']} < valid ≤ {cfg['valid_end']} < test."
    )
    a("")
    sp = pd.DataFrame(results["split"])
    a(
        md(
            sp.rename(
                columns={
                    "split": "Tập",
                    "windows": "Số cửa sổ",
                    "positives": "Số dương (vỡ nợ ≤ h năm)",
                    "rate": "Tỉ lệ dương",
                }
            ),
            "{:.4f}",
        )
    )
    a("")
    mi = results["mining"]
    a(
        f"**Khai phá:** IA-ESP tìm {mi['ia_patterns']:,} mẫu phổ biến trong {mi['ia_seconds']:.1f}s → "
        f"{mi['n_esp_ia']:,} (mẫu, tầng ngành) đạt chuẩn ESP (GR ≥ {cfg['min_gr']}, FDR q ≤ {cfg['alpha_fdr']}, productive). "
        f"Bản global: {mi['gl_patterns']:,} mẫu → {mi['n_esp_gl']:,} ESP."
    )
    a("")

    # ---- key findings, computed (never hand-written) so they stay true for any dataset
    a("## Phát hiện chính (tự động tính từ kết quả)")
    a("")
    tt = test.set_index("model")
    best = tt["PR-AUC"].idxmax()
    a(
        f"- PR-AUC cao nhất trên test: **{best}** = {tt.loc[best, 'PR-AUC']:.3f} "
        f"(tỉ lệ dương nền = {sp.loc[sp.split == 'test', 'rate'].iloc[0]:.3f})."
    )

    def cmp(ref, vs, metric="PR-AUC"):
        r = diffs[(diffs.reference == ref) & (diffs.versus == vs) & (diffs.metric == metric)]
        if r.empty:
            return None
        r = r.iloc[0]
        if r.lo > 0:
            verdict = f"{ref.split(' ', 1)[0]} tốt hơn có ý nghĩa ở mức 5%"
        elif r.hi < 0:
            verdict = f"{ref.split(' ', 1)[0]} kém hơn có ý nghĩa ở mức 5%"
        else:
            verdict = "khác biệt chưa có ý nghĩa ở mức 5% (CI chứa 0)"
        return (
            f"{ref} − {vs}: Δ{metric} = {r.mean_diff:+.3f}, CI95% [{r.lo:+.3f}, {r.hi:+.3f}], "
            f"p một phía = {r.p_one_sided:.3f} → {verdict}"
        )

    for ref, vs in [
        ("M4 Hybrid (B4+IA-ESP)", "B4 GBDT-Raw+IndNorm"),
        ("M3 IA-ESP-LR", "M1 G-ESP (CAEP)"),
        ("M3 IA-ESP-LR", "B1 Logit-Ratios"),
        ("M3 IA-ESP-LR", "B4 GBDT-Raw+IndNorm"),
    ]:
        s = cmp(ref, vs)
        if s:
            a(f"- {s}.")
    if {"M2 IA-ESP (CAEP)", "M1 G-ESP (CAEP)"} <= set(tt.index):
        a(
            f"- Nhận biết ngành trong khai phá: IA-ESP (CAEP) PR-AUC {tt.loc['M2 IA-ESP (CAEP)', 'PR-AUC']:.3f} "
            f"so với G-ESP (CAEP) {tt.loc['M1 G-ESP (CAEP)', 'PR-AUC']:.3f}."
        )
    if abl is not None:
        full = abl[abl.variant.str.startswith("Full")]["PR-AUC"].iloc[0]
        worst = abl.loc[abl["PR-AUC"].idxmin()]
        a(
            f"- Ablation: bỏ thành phần **{worst.variant.lstrip('- ')}** làm PR-AUC giảm mạnh nhất "
            f"({full:.3f} → {worst['PR-AUC']:.3f})."
        )
    lt2 = lead[lead.years_before == 2].set_index("model")["detection_rate"]
    if len(lt2):
        a(
            f"- Phát hiện trước 2 năm (FPR≈{cfg['alarm_fpr']:.0%}): "
            + ", ".join(f"{m.split(' ', 1)[0]} {v:.0%}" for m, v in lt2.items())
            + "."
        )
    a("")

    a("## 1. Kết quả chính trên tập test")
    a("")
    t = test.copy()
    t = t.merge(ci, left_on="model", right_index=True)
    t["ROC-AUC [95% CI]"] = [f"{r['ROC-AUC']:.3f} [{r.auc_lo:.3f}, {r.auc_hi:.3f}]" for _, r in t.iterrows()]
    t["PR-AUC [95% CI]"] = [f"{r['PR-AUC']:.3f} [{r.ap_lo:.3f}, {r.ap_hi:.3f}]" for _, r in t.iterrows()]
    a(md(t[["model", "ROC-AUC [95% CI]", "PR-AUC [95% CI]", "KS", "Brier", "Recall@5%", "Precision@5%", "Lift@5%"]]))
    a("")
    a("![ROC/PR](figures/05_roc_pr.png)")
    a("")
    a("![CI](figures/06_metric_ci.png)")
    a("")
    a("**Kiểm định cặp (firm-clustered bootstrap, một phía, H1: mô hình tham chiếu tốt hơn):**")
    a("")
    d = diffs.copy()
    d["Δ [95% CI]"] = [f"{r.mean_diff:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]" for r in d.itertuples()]
    a(md(d[["reference", "versus", "metric", "Δ [95% CI]", "p_one_sided"]], "{:.3f}"))
    a("")

    a("## 2. Cảnh báo sớm: phát hiện được bao nhiêu năm trước khi vỡ nợ?")
    a("")
    a(
        f"Ngưỡng cảnh báo của mỗi mô hình được đặt trên **tập validation** sao cho tỉ lệ báo động giả = {cfg['alarm_fpr']:.0%}, "
        "rồi áp nguyên lên test."
    )
    a("")
    lt = lead.pivot_table(index="model", columns="years_before", values="detection_rate")
    lt.columns = ["False-alarm rate (DN lành mạnh)" if c == 0 else f"Phát hiện trước {c} năm" for c in lt.columns]
    a(md(lt.reset_index()))
    a("")
    a("![Lead time](figures/07_lead_time.png)")
    a("")

    a("## 3. Các mẫu tuần tự nổi bật theo ngành (diễn giải được)")
    a("")
    a("![Industry levels](figures/01_industry_levels.png)")
    a("")
    a("![ESP heatmap](figures/03_esp_heatmap.png)")
    a("")
    esps = miner.esps
    for g in miner.groups:
        top = esps[(esps.stratum == g) & (esps.n_elements >= 2)].head(5)
        if top.empty:
            continue
        a(f"**{g}** — top ESP nhiều bước:")
        a("")
        a(
            md(
                top[["pattern", "supp_pos", "supp_neg", "gr", "q", "type"]].rename(
                    columns={"supp_pos": "supp(distress)", "supp_neg": "supp(healthy)", "gr": "GR"}
                ),
                "{:.3g}",
            )
        )
        a("")
    a("![Specificity](figures/04_specificity.png)")
    a("")
    typ = esps[esps.stratum != "ALL"].groupby("type").size().rename("số ESP (mẫu × ngành)").reset_index()
    a(md(typ))
    a("")
    a("**Hệ số lớn nhất của IA-ESP-LR** (đặc trưng = mẫu × ngành):")
    a("")
    a(md(coefs.head(12)))
    a("")
    if results.get("case"):
        c = results["case"]
        a(
            f"**Case study:** doanh nghiệp {c['firm_id']} ({c['industry']}) vỡ nợ năm {c['distress_year']}. "
            f"IA-ESP-LR báo động liên tục từ năm quan sát {c['alarm_run_start']} "
            f"(trước {c['lead_years']} năm); số báo động giả trước đó: {c['earlier_false_alarms']}."
        )
        a("")
        a("![Case](figures/10_case_study.png)")
        a("")

    if abl is not None:
        a("## 4. Ablation")
        a("")
        cols = [
            c
            for c in [
                "variant",
                "ROC-AUC",
                "PR-AUC",
                "Recall@5%",
                "n_frequent",
                "mine_s",
                "min_sup_used",
                "n_esp",
                "n_features",
            ]
            if c in abl.columns
        ]
        a(md(abl[cols], "{:.3f}"))
        a("")
        a(
            "*n_frequent = số mẫu phổ biến được khai phá, mine_s = thời gian khai phá (giây) của lần chạy thành công, min_sup_used = minsup thực dùng (tự nâng ×1.5 khi vượt ngân sách 400k mẫu), n_esp = số (mẫu, tầng) đạt chuẩn ESP, "
            "n_features = số đặc trưng đưa vào mô hình.*"
        )
        a("")
        a("![Ablation](figures/08_ablation.png)")
        a("")

    if sens is not None:
        a("## 5. Chọn tham số trên validation: cửa sổ W × ngưỡng growth rate ρ")
        a("")
        a(
            f"PR-AUC của IA-ESP-LR trên validation; cấu hình tốt nhất được dùng cho mọi kết quả test: "
            f"**W = {cfg['window']}, ρ = {cfg['min_gr']:g}**."
        )
        a("")
        piv = sens.pivot_table(index="window", columns="min_gr", values="PR-AUC")
        piv.columns = [f"ρ = {c:g}" for c in piv.columns]
        a(md(piv.reset_index().rename(columns={"window": "W"})))
        a("")
    if tuning is not None:
        a(f"**Chọn top_k trên validation** (PR-AUC của IA-ESP-LR) → chọn top_k = {cfg['top_k']}:")
        a("")
        a(md(tuning[["top_k", "ROC-AUC", "PR-AUC", "Recall@5%"]]))
        a("")

    a("## 6. Tập validation (dùng để chọn ngưỡng, không dùng để báo cáo)")
    a("")
    a(md(val[["model", "ROC-AUC", "PR-AUC", "KS", "Recall@5%"]]))
    a("")
    a(f"*Thời gian chạy: {results['runtime_min']:.1f} phút.*")
    (out / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
