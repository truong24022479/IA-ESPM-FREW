import { cached, esc, fmt, setHeader } from "../lib.js";
import { hbars, lineChart } from "../charts.js";
import { ci, code, labHero, MODEL_VI, section, sig } from "./lab-common.js";

const M3 = "M3 IA-ESP-LR", POOL = "Pooled ESP-LR", HB = "HB-ESP-LR";
const GROUP_VI = { "industry-specific": "riêng ngành", shared: "nhiều ngành", universal: "mọi ngành", "pooled (ALL)": "toàn thị trường" };

export default async function labExperiments(el) {
  const d = await cached("/api/lab/experiments");
  setHeader("Lab · Phân tích sâu E1–E6", "Khai phá theo ngành hay khai phá gộp: nguyên nhân và độ vững");
  const e1 = [...d.e1].sort((a, b) => a.train_failures - b.train_failures);
  const e2 = d.e2.filter(r => r.scope === "all ESPs" && r.family === "industry-aware mining");
  const e3 = d.e3, real = e3.find(r => r.partition === "real industries"), none = e3.find(r => r.partition.startsWith("none"));
  const rnd = e3.filter(r => r.partition.startsWith("random"));
  const rndMean = rnd.reduce((a, r) => a + r.pr_auc, 0) / rnd.length;
  const fr = [...new Set(d.e4.map(r => r.frac))].sort((a, b) => a - b);
  const agg = (f, k) => { const g = d.e4.filter(r => r.frac === f).map(r => r[k]); return { m: g.reduce((a, b) => a + b, 0) / g.length, lo: Math.min(...g), hi: Math.max(...g) }; };
  const nfail = fr.map(f => Math.round(d.e4.filter(r => r.frac === f).reduce((a, r) => a + r.train_failures, 0) / d.e4.filter(r => r.frac === f).length));
  const hb = d.summary?.hb_params || {};
  const hbTest = Object.fromEntries(d.e5_test.map(r => [r.model, r]));
  const sp = d.summary?.e1_spearman;
  const spec = e2.find(r => r.group === "industry-specific"), pooled = e2.find(r => r.group === "pooled (ALL)");
  const e6sig = d.e6.filter(r => { const m = String(r[`${M3} - pooled`] || "").match(/\[(-?[\d.]+),\s*([+-]?[\d.]+)\]/); return m && +m[2] < 0; }).length;
  const e6cols = Object.keys(d.e6[0]).filter(k => !["variant", "test_windows", "test_failures"].includes(k) && !k.includes(" - "));

  el.innerHTML = `<div class="stack">
  ${labHero("experiments", {
    question: `Nên khai phá ESP riêng cho từng ngành hay gộp toàn thị trường? Chương 4 cho thấy khai phá gộp tốt hơn. Sáu thực nghiệm sau tìm <b>nguyên nhân</b>, thử một cách kết hợp hai mức có nguyên tắc và kiểm tra độ vững; mọi lựa chọn đều trên tập kiểm định.`,
    kpis: [
      { label: "E1 · tương quan ca huấn luyện ~ lợi ích", value: sp ? `ρ = ${fmt.num(sp[0], 2)}` : "–", foot: sp ? `Spearman, p = ${fmt.num(sp[1], 2)} (10 ngành)` : "" },
      { label: "E2 · ESP riêng ngành lặp lại trên test", value: spec ? fmt.pct(spec.gr_test_ge_rho, 0) : "–", foot: pooled ? `so với ${fmt.pct(pooled.gr_test_ge_rho, 0)} của ESP toàn thị trường` : "" },
      { label: "E3 · nhóm ngẫu nhiên vs ngành thật", value: `${fmt.num(rndMean)} / ${fmt.num(real.pr_auc)}`, foot: `khai phá gộp: ${fmt.num(none.pr_auc)}` },
      { label: "E5 · back-off phân cấp (test)", value: hbTest[HB] ? fmt.num(hbTest[HB]["PR-AUC"]) : "–", foot: `τ = ${hb.tau ?? "–"}, k_all = ${hb.k_all ?? "–"}, k_ind = ${hb.k_ind ?? "–"}` },
    ],
    findings: [
      `<b>Nguyên nhân chính là phân mảnh dữ liệu.</b> Ngành thật (${fmt.num(real.pr_auc)}) tốt hơn nhóm <i>ngẫu nhiên</i> cùng kích thước (${fmt.num(rndMean)}), nên thông tin ngành không vô ích; nhưng mọi cách chia đều kém khai phá gộp (${fmt.num(none.pr_auc)}): cái giá của việc chia nhỏ lớn hơn phần ngành mang lại.`,
      spec ? `ESP riêng ngành <b>khó lặp lại</b>: chỉ ${fmt.pct(spec.gr_test_ge_rho, 0)} còn GR ≥ ρ trên các năm test, GR trung vị co từ ${fmt.num(spec.median_gr_train, 1)} xuống ${fmt.num(spec.median_gr_test, 1)}; ESP toàn thị trường giữ nguyên (${fmt.num(pooled.median_gr_train, 1)} → ${fmt.num(pooled.median_gr_test, 1)}). Đây là "lời nguyền người thắng" của tìm kiếm trên tầng nhỏ.` : "",
      `Theo ngành thấp hơn gộp ở cả ba thiết lập của E6; khoảng tin cậy không chứa 0 ở ${e6sig} trên 3 thiết lập. Back-off phân cấp (E5) chọn trên kiểm định không vượt được khai phá gộp: thông tin ngành nên đi vào <b>ký hiệu hoặc mô hình</b> (B3, B4, M4), không phải vào phân tầng khai phá.`,
    ].filter(Boolean),
  })}

  <div class="grid g-main">
    ${section("E1", "Chẩn đoán theo ngành", `PR-AUC test của khai phá theo ngành trừ khai phá gộp, trong từng ngành, khoảng tin cậy 95%. Sắp theo số ca phá sản huấn luyện.`,
      hbars({ rows: e1.map(r => ({ label: `${r.industry} (${r.train_failures})`, value: r.diff, lo: r.lo, hi: r.hi, dot: true,
        color: r.lo > 0 ? "var(--ok)" : r.hi < 0 ? "var(--risk)" : "var(--text-3)", sub: fmt.signed(r.diff, 3),
        tip: `${r.industry}\n${r.train_failures} ca huấn luyện · ${r.test_failures} ca test\nTheo ngành ${fmt.num(r.pr_auc_industry_aware)} · gộp ${fmt.num(r.pr_auc_pooled)} · B2 ${fmt.num(r.pr_auc_b2)}\nChênh ${fmt.signed(r.diff)} [${fmt.num(r.lo)}; ${fmt.num(r.hi)}]` })),
        fmt: v => fmt.signed(v, 2), width: 760, labelW: 250, rowH: 30, zero: true }),
      `Chỉ ${e1.filter(r => r.hi < 0).length} ngành có chênh lệch âm có ý nghĩa, không ngành nào dương có ý nghĩa. Tương quan Spearman giữa số ca huấn luyện và lợi ích là ${sp ? fmt.num(sp[0], 2) : "–"} (p = ${sp ? fmt.num(sp[1], 2) : "–"}): có xu hướng ngành nhiều dữ liệu hưởng lợi hơn, nhưng với 10 ngành thì chưa đủ bằng chứng.`)}
    ${section("E3", "Ngành thật hay nhóm ngẫu nhiên?", "Khai phá theo tầng với tầng là ngành thật, nhóm ngẫu nhiên cùng kích thước (3 lần), hoặc không phân tầng. Mô hình ESP-LR, PR-AUC test.",
      hbars({ rows: e3.map(r => ({ label: r.partition === "real industries" ? "Ngành thật" : r.partition.startsWith("none") ? "Không phân tầng (gộp)" : `Ngẫu nhiên #${r.seed}`, value: r.pr_auc,
        color: r.partition === "real industries" ? "var(--c2)" : r.partition.startsWith("none") ? "var(--accent)" : "var(--bar-neutral)", bold: !r.partition.startsWith("random") })),
        fmt: v => fmt.num(v, 2), width: 520, labelW: 180, rowH: 34 }),
      `Ngành thật hơn nhóm ngẫu nhiên ${fmt.signed(real.pr_auc - rndMean)}: phân tầng theo ngành có ý nghĩa hơn chia bừa. Nhưng so với không phân tầng, ngành thật vẫn ${fmt.signed(real.pr_auc - none.pr_auc)}, và nhóm ngẫu nhiên còn tệ hơn: phần lớn thiệt hại đến từ việc chia nhỏ dữ liệu.`)}
  </div>

  <div class="grid g-2">
    ${section("E2", "ESP có lặp lại ngoài mẫu?", "Các ESP khai phá trên năm ≤ 2010 được đo lại trên các năm test. Tỉ lệ còn GR ≥ ρ, theo loại mẫu.",
      hbars({ rows: e2.map(r => ({ label: `${GROUP_VI[r.group] || r.group} (${fmt.int(r.n_esps)})`, value: r.gr_test_ge_rho,
        color: r.group === "pooled (ALL)" ? "var(--accent)" : r.group === "industry-specific" ? "var(--c2)" : "var(--bar-neutral)",
        tip: `${GROUP_VI[r.group] || r.group}: ${fmt.int(r.n_esps)} ESP\nCùng chiều trên test: ${fmt.pct(r.direction_replicates)}\nGR test ≥ ρ: ${fmt.pct(r.gr_test_ge_rho)}\nCó ý nghĩa q ≤ 0,05 trên test: ${fmt.pct(r.significant_q05)}\nGR trung vị train → test: ${fmt.num(r.median_gr_train, 1)} → ${fmt.num(r.median_gr_test, 1)}\nCa test trung vị: ${fmt.num(r.median_test_failures, 0)}` })),
        fmt: v => fmt.pct(v, 0), width: 600, labelW: 210, rowH: 34, min: 0, max: 1 })
      + `<div class="table-wrap" style="margin-top:10px"><table class="t"><thead><tr><th>Loại</th><th class="num">GR train</th><th class="num">GR test</th><th class="num">Ý nghĩa (test)</th><th class="num">Ca test</th></tr></thead><tbody>
        ${e2.map(r => `<tr><td class="nowrap">${esc(GROUP_VI[r.group] || r.group)}</td><td class="num">${fmt.num(r.median_gr_train, 1)}</td><td class="num"><b>${fmt.num(r.median_gr_test, 1)}</b></td><td class="num">${fmt.pct(r.significant_q05, 0)}</td><td class="num">${fmt.num(r.median_test_failures, 0)}</td></tr>`).join("")}</tbody></table></div>`,
      `Hầu hết ESP vẫn giữ đúng chiều, nhưng ESP riêng ngành chỉ có ý nghĩa thống kê trên test ở ${fmt.pct(spec?.significant_q05, 0)} trường hợp, phần lớn do mỗi ngành chỉ có khoảng ${fmt.num(spec?.median_test_failures, 0)} ca test. GR co lại mạnh: ước lượng trên tầng nhỏ bị phóng đại.`)}
    ${section("E4", "Đường học", "Lấy mẫu 25–100% DN huấn luyện (3 lần). Nếu chỉ thiếu dữ liệu, khai phá theo ngành sẽ đuổi kịp khi dữ liệu tăng.",
      lineChart({ xs: nfail, fmtX: v => fmt.int(v), fmtY: v => fmt.num(v, 2), xLabel: "số ca phá sản huấn luyện", yLabel: "PR-AUC test", yMin: 0, width: 600, height: 290, labelW: 130,
        series: [
          { name: "Khai phá gộp", color: "var(--accent)", values: fr.map(f => agg(f, POOL).m), band: [fr.map(f => agg(f, POOL).lo), fr.map(f => agg(f, POOL).hi)] },
          { name: "Theo ngành (M3)", color: "var(--c2)", values: fr.map(f => agg(f, M3).m), band: [fr.map(f => agg(f, M3).lo), fr.map(f => agg(f, M3).hi)] }] }),
      `Khoảng cách giữa hai đường ${gapNote(agg(fr[0], M3).m - agg(fr[0], POOL).m, agg(fr.at(-1), M3).m - agg(fr.at(-1), POOL).m)} (${fmt.signed(agg(fr[0], M3).m - agg(fr[0], POOL).m)} ở ${fmt.pct(fr[0], 0)} so với ${fmt.signed(agg(fr.at(-1), M3).m - agg(fr.at(-1), POOL).m)} ở 100%). Với ${nfail.at(-1)} ca, dữ liệu Mỹ chưa đủ lớn để khai phá theo ngành có lợi.`)}
  </div>

  <div class="stack">
    ${section("E5", "Back-off phân cấp", `ESP toàn thị trường + ESP ngành chỉ cho ngành có ≥ τ ca huấn luyện. τ, k_all, k_ind chọn trên kiểm định (${d.e5_selection.length} cấu hình).`,
      `<div class="grid" style="align-items:center;grid-template-columns:minmax(0,1fr) minmax(0,1.25fr)">` + hbars({ rows: d.e5_test.sort((a, b) => b["PR-AUC"] - a["PR-AUC"]).map(r => ({ label: `${code(r.model)} · ${MODEL_VI[r.model] || r.model}`, value: r["PR-AUC"], lo: r.ap_lo, hi: r.ap_hi,
        color: r.model === HB ? "var(--c3)" : r.model === POOL ? "var(--accent)" : r.model === M3 ? "var(--c2)" : "var(--bar-neutral)", bold: r.model === HB })),
        fmt: v => fmt.num(v, 2), width: 640, labelW: 300, rowH: 34 })
      + `<div class="table-wrap"><table class="t"><thead><tr><th>So sánh cặp</th><th class="num">Δ PR-AUC</th><th class="num">KTC 95%</th><th></th></tr></thead><tbody>${d.e5_paired.filter(r => r.metric === "PR-AUC").map(r => `<tr><td class="nowrap">HB − ${esc(r.versus)}</td><td class="num">${fmt.signed(r.mean_diff)}</td><td class="num">${ci(r.lo, r.hi)}</td><td>${sig(r.lo, r.hi)}</td></tr>`).join("")}</tbody></table></div></div>`,
      `Kiểm định chọn τ = ${hb.tau}: giữ ESP ngành cho mọi ngành, kèm ${hb.k_all} ESP toàn thị trường. Trên test, back-off ngang M3 và vẫn thấp hơn khai phá gộp thuần. Lựa chọn trên kiểm định không chuyển thành lợi ích trên test: dấu hiệu quá khớp vào giai đoạn 2011–2013.`)}
    ${section("E6", "Độ vững", "Lặp lại so sánh chính với chân trời 1 năm và với cách chia thời gian sớm hơn.",
      `<div class="table-wrap"><table class="t"><thead><tr><th>Thiết lập</th><th class="num">Ca test</th>${e6cols.map(k => `<th class="num">${esc(code(k))}</th>`).join("")}<th class="num">M3 − gộp</th></tr></thead><tbody>
      ${d.e6.map(r => { const best = Math.max(...e6cols.map(k => r[k])); return `<tr><td class="small">${esc(r.variant.replace("main", "chính").replace("next-year filing", "nộp đơn năm sau").replace("earlier split", "chia sớm hơn"))}</td><td class="num">${fmt.int(r.test_failures)}</td>
        ${e6cols.map(k => `<td class="num" style="${r[k] === best ? "font-weight:700;color:var(--accent)" : ""}">${fmt.num(r[k])}</td>`).join("")}<td class="num small">${diffCI(r[`${M3} - pooled`])}</td></tr>`; }).join("")}</tbody></table></div>`,
      `Trong cả ba thiết lập, B2 (GBDT) tốt nhất và khai phá theo ngành thấp hơn khai phá gộp; khoảng tin cậy của chênh lệch không chứa 0 ở ${e6sig} trên 3 thiết lập${e6sig < 3 ? ", thiết lập còn lại có cận trên sát 0" : ""}. Thứ tự các mô hình còn lại chỉ đổi chỗ giữa những cặp sát nhau. Hướng của kết luận không phụ thuộc vào một lựa chọn chia dữ liệu cụ thể.`)}
  </div>

  <div class="callout info">${'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/></svg>'}<div>
    <b>Bài học về khai phá dữ liệu.</b> Phân tầng khai phá nhân số phép thử và chia nhỏ dữ liệu. Khi mỗi tầng chỉ có vài chục trường hợp dương, mẫu "nổi trội" trong tầng phần lớn là nhiễu được chọn lọc, kể cả khi đã có FDR và shrinkage. Thông tin ngành có giá trị (B3/B4 chuẩn hóa theo ngành vẫn tốt), nhưng nên đưa vào ở bước biểu diễn và mô hình hơn là ở bước tìm mẫu.</div></div>
  </div>`;
}

// "-0.053 [-0.093, -0.015]" (as written by the experiments) -> signed value + interval
function diffCI(txt) {
  const m = String(txt || "").match(/([+-]?[\d.]+)\s*\[([+-]?[\d.]+),\s*([+-]?[\d.]+)\]/);
  return m ? `${fmt.signed(+m[1])}<br>${ci(+m[2], +m[3])}` : esc(txt || "");
}

// how the M3 - pooled gap moves from the smallest to the full training sample
function gapNote(first, last) {
  const d = Math.abs(last) - Math.abs(first);
  return d < -0.01 ? "thu hẹp dần nhưng chưa khép lại" : d > 0.01 ? "rộng ra" : "gần như không đổi";
}
