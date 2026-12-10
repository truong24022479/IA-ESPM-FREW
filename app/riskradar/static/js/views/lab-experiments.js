import { cached, esc, fmt, setHeader } from "../lib.js";
import { hbars, lineChart } from "../charts.js";
import { ci, code, labHero, MODEL_VI, section, sig } from "./lab-common.js";

const M3 = "M3 IA-ESP-LR", POOL = "Pooled ESP-LR", HB = "HB-ESP-LR";
const GROUP_VI = { "industry-specific": "riêng ngành", shared: "nhiều ngành", universal: "mọi ngành", "pooled (ALL)": "toàn thị trường" };

export default async function labExperiments(el) {
  const d = await cached("/api/lab/experiments");
  setHeader("Lab · Phân tích sâu E1–E6, E9–E11", "Khai phá theo ngành hay khai phá gộp: nguyên nhân và độ vững");
  const e1 = [...d.e1].sort((a, b) => a.train_failures - b.train_failures);
  const e2 = d.e2.filter(r => r.scope === "all ESPs" && r.family === "industry-aware mining");
  const e3 = d.e3, real = e3.find(r => r.partition === "real industries"), none = e3.find(r => r.partition.startsWith("none"));
  const rnd = e3.filter(r => r.partition.startsWith("random"));
  const rndMean = rnd.reduce((a, r) => a + r.pr_auc, 0) / rnd.length;
  const rndLo = Math.min(...rnd.map(r => r.pr_auc)), rndHi = Math.max(...rnd.map(r => r.pr_auc));
  const nGe = rnd.filter(r => r.pr_auc >= real.pr_auc).length, rankP = (1 + nGe) / (rnd.length + 1);
  const e3sig = rankP <= 0.05;
  const e4s = Object.fromEntries((d.summary?.e4 || []).map(r => [r.frac, r]));
  const fr = [...new Set(d.e4.map(r => r.frac))].sort((a, b) => a - b);
  const agg = (f, k) => { const g = d.e4.filter(r => r.frac === f).map(r => r[k]); return { m: g.reduce((a, b) => a + b, 0) / g.length, lo: Math.min(...g), hi: Math.max(...g) }; };
  const nfail = fr.map(f => Math.round(d.e4.filter(r => r.frac === f).reduce((a, r) => a + r.train_failures, 0) / d.e4.filter(r => r.frac === f).length));
  const hb = d.summary?.hb_params || {};
  const hbTest = Object.fromEntries(d.e5_test.map(r => [r.model, r]));
  const sp = d.summary?.e1_spearman;
  const spec = e2.find(r => r.group === "industry-specific"), pooled = e2.find(r => r.group === "pooled (ALL)");
  const e6sig = d.e6.filter(r => { const m = String(r[`${M3} - pooled`] || "").match(/\[(-?[\d.]+),\s*([+-]?[\d.]+)\]/); return m && +m[2] < 0; }).length;
  const e6cols = Object.keys(d.e6[0]).filter(k => !["variant", "test_windows", "test_failures"].includes(k) && !k.includes(" - "));
  const e9 = d.e9 || [], cell = k => e9.find(r => r.cell.startsWith(k) && !r.cell.includes("same budget"));
  const e9same = k => e9.find(r => r.cell.startsWith(k) && r.cell.includes("same budget"));
  const e9d = v => (d.e9_paired || []).find(r => r.versus === v);
  const e10 = d.e10 || {};

  el.innerHTML = `<div class="stack">
  ${labHero("experiments", {
    question: `Nên khai phá ESP riêng cho từng ngành hay gộp toàn thị trường? Chương 4 cho thấy khai phá gộp tốt hơn. Các thực nghiệm sau (E1–E6, E9–E11) tìm <b>nguyên nhân</b>, thử các cách kết hợp hai mức có nguyên tắc và kiểm tra độ vững bằng hoán vị, stability selection và 100 lần chia ngẫu nhiên; mọi lựa chọn đều trên tập kiểm định.`,
    kpis: [
      { label: "E1 · tương quan số cửa sổ dương ~ lợi ích", value: sp ? `ρ = ${fmt.num(sp[0], 2)}` : "–", foot: sp ? `Spearman, p = ${fmt.num(sp[1], 2)} (10 ngành)` : "" },
      { label: "E2 · ESP riêng ngành lặp lại trên test", value: spec ? fmt.pct(spec.gr_test_ge_rho, 0) : "–", foot: pooled ? `so với ${fmt.pct(pooled.gr_test_ge_rho, 0)} của ESP toàn thị trường` : "" },
      { label: "E3 · nhóm ngẫu nhiên vs ngành thật", value: `${fmt.num(rndMean)} / ${fmt.num(real.pr_auc)}`, foot: `trung bình ${rnd.length} lần; khai phá gộp: ${fmt.num(none.pr_auc)}` },
      { label: "E5 · back-off phân cấp (test)", value: hbTest[HB] ? fmt.num(hbTest[HB]["PR-AUC"]) : "–", foot: `τ = ${hb.tau ?? "–"}, k_all = ${hb.k_all ?? "–"}, k_ind = ${hb.k_ind ?? "–"}` },
    ],
    findings: [
      `<b>Nguyên nhân chính là phân mảnh dữ liệu.</b> Mọi cách chia, theo ngành thật hay ngẫu nhiên (${rnd.length} lần), đều kém khai phá gộp (${fmt.num(none.pr_auc)}). Ngành thật (${fmt.num(real.pr_auc)}) cao hơn trung bình nhóm <i>ngẫu nhiên</i> cùng kích thước (${fmt.num(rndMean)}), ${e3sig ? `và chỉ ${nGe}/${rnd.length} lần chia ngẫu nhiên đạt ngang hoặc hơn (p theo hạng ${fmt.num(rankP, 3)})` : `nhưng ${nGe}/${rnd.length} lần chia ngẫu nhiên đạt ngang hoặc hơn (p theo hạng ${fmt.num(rankP, 2)}), nên chưa đủ bằng chứng ngành mang tín hiệu riêng`}.`,
      spec ? `ESP riêng ngành <b>khó lặp lại</b>: chỉ ${fmt.pct(spec.gr_test_ge_rho, 0)} còn GR ≥ ρ trên các năm test, GR trung vị co từ ${fmt.num(spec.median_gr_train, 1)} xuống ${fmt.num(spec.median_gr_test, 1)}; ESP toàn thị trường giữ nguyên (${fmt.num(pooled.median_gr_train, 1)} → ${fmt.num(pooled.median_gr_test, 1)}). Đây là "lời nguyền người thắng" của tìm kiếm trên tầng nhỏ.` : "",
      `Theo ngành thấp hơn gộp ở cả ba thiết lập của E6; khoảng tin cậy không chứa 0 ở ${e6sig} trên 3 thiết lập. Back-off phân cấp (E5) chọn trên kiểm định không vượt được khai phá gộp.`,
      e9.length ? `Bảng 2×2 (E9): khai phá gộp tốt hơn khai phá theo ngành với <b>cả hai</b> cách ký hiệu hóa, còn ký hiệu hóa theo ngành không giúp thêm (${fmt.num(cell("C")["PR-AUC"])} so với ${fmt.num(cell("D")["PR-AUC"])} khi khai phá theo ngành). Trên dữ liệu này, ngành chỉ còn vai trò intercept trong mô hình.` : "",
    ].filter(Boolean),
  })}

  <div class="grid g-main">
    ${section("E1", "Chẩn đoán theo ngành", `PR-AUC test của khai phá theo ngành trừ khai phá gộp, trong từng ngành, khoảng tin cậy 95%. Sắp theo số cửa sổ dương huấn luyện.`,
      hbars({ rows: e1.map(r => ({ label: `${r.industry} (${r.train_failures})`, value: r.diff, lo: r.lo, hi: r.hi, dot: true,
        color: r.lo > 0 ? "var(--ok)" : r.hi < 0 ? "var(--risk)" : "var(--text-3)", sub: fmt.signed(r.diff, 3),
        tip: `${r.industry}\n${r.train_failures} cửa sổ dương train · ${r.test_failures} test\nTheo ngành ${fmt.num(r.pr_auc_industry_aware)} · gộp ${fmt.num(r.pr_auc_pooled)} · B2 ${fmt.num(r.pr_auc_b2)}\nChênh ${fmt.signed(r.diff)} [${fmt.num(r.lo)}; ${fmt.num(r.hi)}]` })),
        fmt: v => fmt.signed(v, 2), width: 760, labelW: 250, rowH: 30, zero: true }),
      `Chỉ ${e1.filter(r => r.hi < 0).length} ngành có chênh lệch âm có ý nghĩa, không ngành nào dương có ý nghĩa. Tương quan Spearman giữa số cửa sổ dương huấn luyện và lợi ích là ${sp ? fmt.num(sp[0], 2) : "–"} (p = ${sp ? fmt.num(sp[1], 2) : "–"}): có xu hướng ngành nhiều dữ liệu hưởng lợi hơn, nhưng với 10 ngành thì chưa đủ bằng chứng.`)}
    ${section("E3", "Ngành thật hay nhóm ngẫu nhiên?", `Khai phá theo tầng với tầng là ngành thật, nhóm ngẫu nhiên cùng kích thước (${rnd.length} lần), hoặc không phân tầng. Sự kiện vẫn ký hiệu theo ngành thật. Mô hình ESP-LR, PR-AUC test.`,
      hbars({ rows: [
        { label: "Không phân tầng (gộp)", value: none.pr_auc, color: "var(--accent)", bold: true },
        { label: "Ngành thật", value: real.pr_auc, color: "var(--c2)", bold: true },
        { label: `Nhóm ngẫu nhiên (${rnd.length} lần)`, value: rndMean, lo: rndLo, hi: rndHi, color: "var(--bar-neutral)", sub: `${fmt.num(rndMean)} (${fmt.num(rndLo)}–${fmt.num(rndHi)})`,
          tip: `Nhóm ngẫu nhiên cùng kích thước, ${rnd.length} lần\ntrung bình ${fmt.num(rndMean)} · độ lệch chuẩn ${fmt.num(Math.sqrt(rnd.reduce((t, r) => t + (r.pr_auc - rndMean) ** 2, 0) / (rnd.length - 1)))}\n${nGe} lần đạt ≥ ngành thật (${fmt.num(real.pr_auc)})\nthấp nhất ${fmt.num(rndLo)} · cao nhất ${fmt.num(rndHi)}` }] ,
        fmt: v => fmt.num(v, 2), width: 520, labelW: 200, rowH: 38 }),
      `Ngành thật cao hơn trung bình nhóm ngẫu nhiên ${fmt.signed(real.pr_auc - rndMean)}; ${nGe}/${rnd.length} lần chia ngẫu nhiên đạt ngang hoặc hơn ngành thật, p một phía theo hạng = (1 + ${nGe})/(${rnd.length} + 1) = ${fmt.num(rankP, 3)}. ${e3sig ? "Phân tầng theo ngành có ý nghĩa hơn chia bừa." : "Vì vậy chưa thể khẳng định ngành mang tín hiệu riêng cho việc phân tầng."} Điều chắc chắn hơn: so với không phân tầng, ngành thật ${fmt.signed(real.pr_auc - none.pr_auc)} và ${rnd.filter(r => r.pr_auc >= none.pr_auc).length}/${rnd.length} lần chia ngẫu nhiên đạt tới mức gộp, nên thiệt hại chủ yếu đến từ việc chia nhỏ dữ liệu. Thanh xám: trung bình; vạch: thấp nhất–cao nhất.`)}
  </div>

  <div class="grid g-2">
    ${section("E2", "ESP có lặp lại ngoài mẫu?", "Các ESP khai phá trên năm ≤ 2010 được đo lại trên các năm test. Tỉ lệ còn GR ≥ ρ, theo loại mẫu.",
      hbars({ rows: e2.map(r => ({ label: `${GROUP_VI[r.group] || r.group} (${fmt.int(r.n_esps)})`, value: r.gr_test_ge_rho,
        color: r.group === "pooled (ALL)" ? "var(--accent)" : r.group === "industry-specific" ? "var(--c2)" : "var(--bar-neutral)",
        tip: `${GROUP_VI[r.group] || r.group}: ${fmt.int(r.n_esps)} ESP\nCùng chiều trên test: ${fmt.pct(r.direction_replicates)}\nGR test ≥ ρ: ${fmt.pct(r.gr_test_ge_rho)}\nCó ý nghĩa q ≤ 0,05 trên test: ${fmt.pct(r.significant_q05)}\nGR trung vị train → test: ${fmt.num(r.median_gr_train, 1)} → ${fmt.num(r.median_gr_test, 1)}\nCa test trung vị: ${fmt.num(r.median_test_failures, 0)}` })),
        fmt: v => fmt.pct(v, 0), width: 600, labelW: 210, rowH: 34, min: 0, max: 1 })
      + `<div class="table-wrap" style="margin-top:10px"><table class="t"><thead><tr><th>Loại</th><th class="num">GR train</th><th class="num">GR test</th><th class="num">Ý nghĩa (test)</th><th class="num">Ca test</th></tr></thead><tbody>
        ${e2.map(r => `<tr><td class="nowrap">${esc(GROUP_VI[r.group] || r.group)}</td><td class="num">${fmt.num(r.median_gr_train, 1)}</td><td class="num"><b>${fmt.num(r.median_gr_test, 1)}</b></td><td class="num">${fmt.pct(r.significant_q05, 0)}</td><td class="num">${fmt.num(r.median_test_failures, 0)}</td></tr>`).join("")}</tbody></table></div>`,
      `Hầu hết ESP vẫn giữ đúng chiều, nhưng ESP riêng ngành chỉ có ý nghĩa thống kê trên test ở ${fmt.pct(spec?.significant_q05, 0)} trường hợp, phần lớn do mỗi ngành chỉ có khoảng ${fmt.num(spec?.median_test_failures, 0)} cửa sổ dương test. GR co lại mạnh: ước lượng trên tầng nhỏ bị phóng đại.`)}
    ${section("E4", "Đường học", `Lấy mẫu 25–75% DN huấn luyện (${d.e4.filter(r => r.frac === fr[0]).length} lần mỗi mức) và 100%. Nếu chỉ thiếu dữ liệu, khai phá theo ngành sẽ đuổi kịp khi dữ liệu tăng. Dải màu: thấp nhất–cao nhất.`,
      lineChart({ xs: nfail, fmtX: v => fmt.int(v), fmtY: v => fmt.num(v, 2), xLabel: "số cửa sổ dương huấn luyện", yLabel: "PR-AUC test", yMin: 0, width: 600, height: 290, labelW: 130,
        series: [
          { name: "Khai phá gộp", color: "var(--accent)", values: fr.map(f => agg(f, POOL).m), band: [fr.map(f => agg(f, POOL).lo), fr.map(f => agg(f, POOL).hi)] },
          { name: "Theo ngành (M3)", color: "var(--c2)", values: fr.map(f => agg(f, M3).m), band: [fr.map(f => agg(f, M3).lo), fr.map(f => agg(f, M3).hi)] }] }),
      `Khoảng cách giữa hai đường ${gapNote(agg(fr[0], M3).m - agg(fr[0], POOL).m, agg(fr.at(-1), M3).m - agg(fr.at(-1), POOL).m)} (${fr.map(f => `${fmt.signed(agg(f, M3).m - agg(f, POOL).m)}${e4s[f]?.gap_lo != null ? ` ${ci(e4s[f].gap_lo, e4s[f].gap_hi)}` : ""} ở ${fmt.pct(f, 0)}`).join("; ")}). Khai phá theo ngành không thắng lần nào trong ${d.e4.filter(r => r.frac < 1).length} lần lấy mẫu. Với ${nfail.at(-1)} ca, dữ liệu Mỹ chưa đủ lớn để khai phá theo ngành có lợi.`)}
  </div>

  <div class="stack">
    ${section("E5", "Back-off phân cấp", `ESP toàn thị trường + ESP ngành chỉ cho ngành có ≥ τ cửa sổ dương huấn luyện. τ, k_all, k_ind chọn trên kiểm định (${d.e5_selection.length} cấu hình).`,
      `<div class="grid" style="align-items:center;grid-template-columns:minmax(0,1fr) minmax(0,1.25fr)">` + hbars({ rows: d.e5_test.sort((a, b) => b["PR-AUC"] - a["PR-AUC"]).map(r => ({ label: `${code(r.model)} · ${MODEL_VI[r.model] || r.model}`, value: r["PR-AUC"], lo: r.ap_lo, hi: r.ap_hi,
        color: r.model === HB ? "var(--c3)" : r.model === POOL ? "var(--accent)" : r.model === M3 ? "var(--c2)" : "var(--bar-neutral)", bold: r.model === HB })),
        fmt: v => fmt.num(v, 2), width: 640, labelW: 300, rowH: 34 })
      + `<div class="table-wrap"><table class="t"><thead><tr><th>So sánh cặp</th><th class="num" title="Trung bình chênh lệch qua 500 lần bootstrap; báo cáo ghi chênh lệch điểm trên toàn tập test, có thể lệch vài phần nghìn">Δ PR-AUC (TB bootstrap)</th><th class="num">KTC 95%</th><th></th></tr></thead><tbody>${d.e5_paired.filter(r => r.metric === "PR-AUC").map(r => `<tr><td class="nowrap">HB − ${esc(r.versus)}</td><td class="num">${fmt.signed(r.mean_diff)}</td><td class="num">${ci(r.lo, r.hi)}</td><td>${sig(r.lo, r.hi)}</td></tr>`).join("")}</tbody></table></div></div>`,
      `Kiểm định chọn τ = ${hb.tau}: giữ ESP ngành cho mọi ngành, kèm ${hb.k_all} ESP toàn thị trường. Trên test, back-off ngang M3 và vẫn thấp hơn khai phá gộp thuần. Lựa chọn trên kiểm định không chuyển thành lợi ích trên test: dấu hiệu quá khớp vào giai đoạn 2011–2013.`)}
    ${section("E6", "Độ vững", "Lặp lại so sánh chính với chân trời 1 năm và với cách chia thời gian sớm hơn.",
      `<div class="table-wrap"><table class="t"><thead><tr><th>Thiết lập</th><th class="num">Ca test</th>${e6cols.map(k => `<th class="num">${esc(code(k))}</th>`).join("")}<th class="num">M3 − gộp</th></tr></thead><tbody>
      ${d.e6.map(r => { const best = Math.max(...e6cols.map(k => r[k])); return `<tr><td class="small">${esc(r.variant.replace("main", "chính").replace("next-year filing", "nộp đơn năm sau").replace("earlier split", "chia sớm hơn"))}</td><td class="num">${fmt.int(r.test_failures)}</td>
        ${e6cols.map(k => `<td class="num" style="${r[k] === best ? "font-weight:700;color:var(--accent)" : ""}">${fmt.num(r[k])}</td>`).join("")}<td class="num small">${diffCI(r[`${M3} - pooled`])}</td></tr>`; }).join("")}</tbody></table></div>`,
      `Trong cả ba thiết lập, B2 (GBDT) tốt nhất và khai phá theo ngành thấp hơn khai phá gộp; khoảng tin cậy của chênh lệch không chứa 0 ở ${e6sig} trên 3 thiết lập${e6sig < 3 ? ", thiết lập còn lại có cận trên sát 0" : ""}. Thứ tự các mô hình còn lại chỉ đổi chỗ giữa những cặp sát nhau. Hướng của kết luận không phụ thuộc vào một lựa chọn chia dữ liệu cụ thể.`)}
  </div>

  ${e9.length ? section("E9", "Bảng 2×2: cách ký hiệu hóa × mức khai phá", "Cùng cửa sổ, cùng tham số, cùng mô hình ESP-LR có intercept ngành; chỉ đổi hai yếu tố. Hai dòng cuối: khai phá gộp được cho đúng số đặc trưng của bản khai phá theo ngành.",
    `<div class="grid" style="align-items:start;grid-template-columns:minmax(0,1fr) minmax(0,1fr)">
      <div class="table-wrap"><table class="t"><thead><tr><th>Ký hiệu hóa \\ Khai phá</th><th class="num">Gộp</th><th class="num">Theo ngành</th></tr></thead><tbody>
        <tr><td>Toàn thị trường</td><td class="num"><b>${fmt.num(cell("A")["PR-AUC"])}</b><br>${ci(cell("A").ap_lo, cell("A").ap_hi)}<div class="faint small">${fmt.int(cell("A").n_features)} đặc trưng</div></td><td class="num">${fmt.num(cell("C")["PR-AUC"])}<br>${ci(cell("C").ap_lo, cell("C").ap_hi)}<div class="faint small">${fmt.int(cell("C").n_features)} đặc trưng</div></td></tr>
        <tr><td>Theo ngành</td><td class="num">${fmt.num(cell("B")["PR-AUC"])}<br>${ci(cell("B").ap_lo, cell("B").ap_hi)}<div class="faint small">${fmt.int(cell("B").n_features)} đặc trưng</div></td><td class="num">${fmt.num(cell("D")["PR-AUC"])}<br>${ci(cell("D").ap_lo, cell("D").ap_hi)}<div class="faint small">${fmt.int(cell("D").n_features)} đặc trưng (M3)</div></td></tr>
      </tbody></table></div>
      <div class="table-wrap"><table class="t"><thead><tr><th>So với D (M3)</th><th class="num" title="Trung bình chênh lệch qua 500 lần bootstrap; báo cáo ghi chênh lệch điểm trên toàn tập test, có thể lệch vài phần nghìn">Δ PR-AUC (TB bootstrap)</th><th class="num">KTC 95%</th><th></th></tr></thead><tbody>
        ${(d.e9_paired || []).map(r => `<tr><td class="small">${esc(r.versus.replace("market-wide", "toàn TT").replace("industry-relative", "theo ngành").replace("per-industry", "khai phá theo ngành").replace("pooled", "gộp").replace("same budget", "cùng số đặc trưng"))}</td><td class="num">${fmt.signed(-r.mean_diff)}</td><td class="num">${ci(-r.hi, -r.lo)}</td><td>${sig(-r.hi, -r.lo)}</td></tr>`).join("")}
      </tbody></table></div></div>`,
    `Khai phá gộp tốt hơn khai phá theo ngành ở cả hai hàng; ký hiệu hóa theo ngành không làm tốt hơn ở cột nào. Khi cho khai phá gộp đúng ${fmt.int(e9same("B")?.n_features)} đặc trưng như M3, chênh lệch B − D thu hẹp từ ${fmt.signed(-(e9d(cell("B").cell)?.mean_diff ?? 0))} còn ${fmt.signed(-(e9same("B") ? e9d(e9same("B").cell)?.mean_diff ?? 0 : 0))}: một phần thua thiệt của khai phá theo ngành đến từ việc có nhiều đặc trưng thưa hơn.`) : ""}

  ${e10Sections(e10)}

  <div class="callout info">${'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/></svg>'}<div>
    <b>Bài học về khai phá dữ liệu.</b> Phân tầng khai phá nhân số phép thử và chia nhỏ dữ liệu. Khi mỗi tầng chỉ có vài chục trường hợp dương, mẫu "nổi trội" trong tầng phần lớn là nhiễu được chọn lọc, kể cả khi đã có FDR và shrinkage. Trên dữ liệu này, đưa ngành vào bước ký hiệu hóa cũng không giúp (E9), GBDT trên tỷ số thô (B2) không thua bản chuẩn hóa theo ngành (B3), và mô hình phân cấp cho phép mỗi ngành lệch khỏi mẫu chung cũng không vượt khai phá gộp (E10c). Ngành thật chỉ nhỉnh hơn trung bình các cách chia ngẫu nhiên (E3), và với 38–157 cửa sổ dương mỗi ngành thì chưa đủ để khai thác riêng.</div></div>
  </div>`;
}

// E10b stability selection, E10c hierarchical ESP-LR
const STAB_VI = {
  "pooled mining": "Khai phá gộp (top 40)",
  shared: "Theo ngành: dùng chung nhiều ngành",
  universal: "Theo ngành: đạt chuẩn ở mọi ngành",
  "industry-specific": "Theo ngành: riêng một ngành",
  "universal (ALL)": "Tầng ALL gắn nhãn phổ quát",
};
const STAB_ORDER = ["pooled mining", "shared", "universal", "industry-specific", "universal (ALL)"];
function e10Sections(e10) {
  if (!e10.stability && !e10.hier_test) return "";
  const stab = STAB_ORDER.map(g => (e10.stability || []).find(r => r.group === g)).filter(Boolean);
  const st = Object.fromEntries((e10.stable_test || []).map(r => [r.model, r]));
  const sp = m => (e10.stable_paired || []).find(r => r.versus === m);
  const ht = Object.fromEntries((e10.hier_test || []).map(r => [r.model, r]));
  const hp = m => (e10.hier_paired || []).find(r => r.versus === m);
  const H = "Hierarchical ESP-LR", SP = "Stable pooled ESP-LR", SI = "Stable per-industry ESP-LR";
  const hb = e10.summary?.hier_params || {};
  const NEW = { [H]: "Phân cấp (E10c)", [SP]: "Gộp, chỉ ESP ổn định (E10b)", [SI]: "Theo ngành, chỉ ESP ổn định (E10b)" };
  const label = m => NEW[m] || `${code(m)} · ${MODEL_VI[m] || m}`;
  const said = r => r ? (r.lo > 0 || r.hi < 0 ? "có ý nghĩa" : "chưa có ý nghĩa") : "–";
  const testRows = (rows, hl) => hbars({ rows: rows.filter(Boolean).map(r => ({ label: label(r.model), value: r["PR-AUC"], lo: r.ap_lo, hi: r.ap_hi,
    color: r.model === hl ? "var(--c3)" : r.model === POOL ? "var(--accent)" : r.model === M3 ? "var(--c2)" : "var(--bar-neutral)", bold: r.model === hl })),
    fmt: v => fmt.num(v, 2), width: 600, labelW: 290, rowH: 34 });
  const byInd = e10.stability_by_industry || [];
  return `<div class="grid g-2">
    ${stab.length ? section("E10b", "Stability selection: ESP có ổn định?", `Khai phá lại trên ${e10.summary?.n_subsamples ?? 20} nửa mẫu doanh nghiệp train; tần suất mỗi ESP đã chọn được chọn lại ở cùng tầng. Thanh: trung vị tần suất; rê chuột để xem tỉ lệ đạt ≥ 60% và ≥ 80%. Bên dưới: mô hình chỉ dùng ESP ổn định (test).`,
      hbars({ rows: stab.map(r => ({ label: `${STAB_VI[r.group] || r.group} (${fmt.int(r.n)})`, value: r.median,
        color: r.group === "pooled mining" ? "var(--accent)" : r.group === "industry-specific" ? "var(--c2)" : "var(--bar-neutral)",
        sub: fmt.pct(r.median, 0), tip: `${STAB_VI[r.group] || r.group}: ${fmt.int(r.n)} ESP\ntrung vị ${fmt.pct(r.median, 0)} · trung bình ${fmt.pct(r.mean, 0)}\n≥ 60%: ${fmt.pct(r.ge_60, 0)} · ≥ 80%: ${fmt.pct(r.ge_80, 0)}` })),
        fmt: v => fmt.pct(v, 0), width: 600, labelW: 290, rowH: 34, min: 0, max: 1 })
      + (st[SP] ? `<div style="margin-top:12px">${testRows([st[SP], st[POOL], st[SI], st[M3]], SP)}</div>` : ""),
      `ESP của khai phá gộp gần như luôn được chọn lại; ESP riêng một ngành chỉ ${fmt.pct(stab.find(r => r.group === "industry-specific")?.median, 0)}${byInd.length ? `, và theo ngành trung vị thấp nhất là ${esc(byInd.reduce((a, b) => (b.median_freq < a.median_freq ? b : a)).stratum)} (${fmt.pct(Math.min(...byInd.map(r => r.median_freq)), 0)})` : ""}. Chỉ giữ ESP ổn định (π = ${st[SP]?.pi ?? "–"}, chọn trên kiểm định): mô hình gộp đạt ${fmt.num(st[SP]?.["PR-AUC"])} so với ${fmt.num(st[POOL]?.["PR-AUC"])} (${fmt.signed(-(sp(SP)?.mean_diff ?? 0))}, ${said(sp(SP))}); bản theo ngành ${fmt.num(st[SI]?.["PR-AUC"])}, ngang M3.`) : ""}
    ${ht[H] ? section("E10c", "Mô hình phân cấp (partial pooling)", `Mỗi mẫu có hệ số chung và một độ lệch theo ngành, co về 0 bằng phạt L2 (độ lớn s). Mẫu chung: 40 ESP gộp; thêm k_ind ESP mỗi ngành. k_ind = 0, s = 0 chính là Pooled ESP-LR. Kiểm định chọn k_ind = ${hb.k_ind ?? "–"}, s = ${hb.s ?? "–"} (${fmt.num(e10.summary?.hier_valid_pr_auc)}).`,
      testRows([ht[H], ht[POOL], ht[M3]], H)
      + `<div class="table-wrap" style="margin-top:10px"><table class="t"><thead><tr><th>Phân cấp so với</th><th class="num" title="Trung bình chênh lệch qua 500 lần bootstrap; báo cáo ghi chênh lệch điểm trên toàn tập test, có thể lệch vài phần nghìn">Δ PR-AUC, TB bootstrap [KTC 95%]</th><th></th></tr></thead><tbody>${[POOL, M3].map(m => hp(m)).filter(Boolean).map(r => `<tr><td class="nowrap">${esc(code(r.versus))}</td><td class="num">${fmt.signed(r.mean_diff)} ${ci(r.lo, r.hi)}</td><td>${sig(r.lo, r.hi)}</td></tr>`).join("")}</tbody></table></div>`,
      `Trên test, mô hình phân cấp ngang M3 và thấp hơn khai phá gộp. Giống back-off E5: kiểm định 2011–2013 ưa mẫu theo ngành, test 2014–2017 thì không. Cho mỗi ngành lệch khỏi mẫu chung, có co, vẫn không bù được độ nhiễu của mẫu ngành khi mỗi ngành chỉ có 38–157 cửa sổ dương huấn luyện.`) : ""}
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
