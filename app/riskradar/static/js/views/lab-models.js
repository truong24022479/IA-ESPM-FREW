import { cached, esc, fmt, setHeader } from "../lib.js";
import { hbars, lineChart } from "../charts.js";
import { ci, code, isESP, labHero, MODEL_VI, modelColor, section, sig } from "./lab-common.js";

const ABL_VI = {
  "Full IA-ESP-LR": "Đầy đủ (M3 IA-ESP-LR)",
  "- industry-relative symbols": "− ký hiệu theo ngành (dùng ngưỡng toàn TT)",
  "- per-industry mining": "− khai phá theo ngành (khai phá gộp)",
  "- Bayesian shrinkage": "− shrinkage Bayes",
  "- FDR control": "− kiểm soát FDR",
  "- productivity pruning": "− lọc productive",
  "- sequence order (itemsets)": "− thứ tự thời gian (chỉ itemset)",
};
const st = { ref: null, metric: "PR-AUC" };

export default async function labModels(el) {
  const [d, s] = await Promise.all([cached("/api/lab/models"), cached("/api/summary")]);
  const te = s.split.find(x => x.split === "test");
  setHeader("Lab · So sánh mô hình", "8 mô hình, cùng dữ liệu, cùng giao thức; khoảng tin cậy bootstrap theo doanh nghiệp");
  const test = [...d.test].sort((a, b) => b["PR-AUC"] - a["PR-AUC"]);
  const valid = Object.fromEntries(d.valid.map(r => [r.model, r]));
  const best = test[0], bestESP = test.find(r => isESP(r.model)), worst = test.at(-1);
  const m3 = test.find(r => r.model.startsWith("M3")), m1 = test.find(r => r.model.startsWith("M1"));
  const full = d.ablation.find(r => r.variant.startsWith("Full"));
  const refs = [...new Set(d.paired.map(r => r.reference))];
  st.ref ??= refs[0];
  const leadModels = [...new Set(d.lead.map(r => r.model))];
  const COLORS = ["var(--accent)", "var(--c2)", "var(--c3)", "var(--c4)"];
  const pick = [d.deployed, bestESP.model, m3.model, test.find(r => r.model.startsWith("B1")).model].filter((v, i, a) => a.indexOf(v) === i);

  el.innerHTML = `<div class="stack">
  ${labHero("models", {
    question: `ESP có giúp dự báo phá sản tốt hơn mô hình chỉ dùng tỷ số tài chính không? Và từng thành phần của phương pháp (ký hiệu theo ngành, khai phá theo ngành, shrinkage, FDR, productive, thứ tự thời gian) đóng góp bao nhiêu?`,
    kpis: [
      { label: "Tốt nhất (test PR-AUC)", value: fmt.num(best["PR-AUC"]), foot: `${code(best.model)} · ${esc(MODEL_VI[best.model] || "")}` },
      { label: "Tốt nhất họ ESP", value: fmt.num(bestESP["PR-AUC"]), foot: `${code(bestESP.model)} · ${esc(MODEL_VI[bestESP.model] || "")}` },
      { label: "ESP thuần (M1)", value: fmt.num(m1["PR-AUC"]), foot: `gấp ${fmt.num(m1["PR-AUC"] / worst["PR-AUC"], 1)} lần ${code(worst.model)} logistic` },
      { label: "Tỉ lệ dương (test)", value: fmt.pct(te.rate), foot: `PR-AUC của mô hình ngẫu nhiên ≈ ${fmt.num(te.rate)}` },
    ],
    findings: [
      `Mô hình tốt nhất trên test là <b>${code(best.model)}</b> (${esc(MODEL_VI[best.model])}), PR-AUC ${fmt.num(best["PR-AUC"])} ${ci(best.ap_lo, best.ap_hi)}. Mô hình kết hợp ESP tốt nhất (${code(bestESP.model)}) đạt ${fmt.num(bestESP["PR-AUC"])}; khác biệt nằm trong khoảng nhiễu bootstrap (mục 4.3).`,
      `Chỉ dùng ESP, mô hình CAEP toàn thị trường (M1, ${fmt.num(m1["PR-AUC"])}) vượt xa logistic trên tỷ số (B1, ${fmt.num(worst["PR-AUC"])}): mẫu tuần tự mang tín hiệu thật. Nhưng phiên bản <b>theo ngành</b> (M3, ${fmt.num(m3["PR-AUC"])}) kém phiên bản gộp; chương 5 tìm nguyên nhân.`,
      full ? `Ablation: bỏ khai phá theo ngành tăng PR-AUC lên ${fmt.num(d.ablation.find(r => r.variant.includes("per-industry"))["PR-AUC"])}; bỏ thứ tự thời gian giảm xuống ${fmt.num(d.ablation.find(r => r.variant.includes("sequence order"))["PR-AUC"])}: <b>thứ tự sự kiện có giá trị</b>, và khai phá gộp tốt hơn khai phá theo ngành.` : "",
    ].filter(Boolean),
  })}

  ${section("4.1", "PR-AUC trên tập test, khoảng tin cậy 95%", `Bootstrap theo doanh nghiệp. Tím: mô hình triển khai; cam: mô hình dùng ESP; xám: mô hình chỉ dùng tỷ số.`,
    hbars({ rows: test.map(r => ({ label: `${code(r.model)} · ${MODEL_VI[r.model] || r.model}`, value: r["PR-AUC"], lo: r.ap_lo, hi: r.ap_hi, color: modelColor(r.model, d.deployed), bold: r.model === d.deployed })),
      fmt: v => fmt.num(v, 2), width: 1000, labelW: 330, rowH: 34, ref: te.rate, refLabel: "ngẫu nhiên" }),
    `Các khoảng tin cậy chồng lên nhau nhiều: với ${fmt.int(te.positives)} ca phá sản trên test, chênh lệch dưới khoảng 0,03 PR-AUC khó phân biệt với nhiễu. Vì vậy so sánh cặp có ghép cặp bootstrap (4.3) quan trọng hơn so thứ hạng.`)}

  <div class="grid g-2">
    ${section("4.2", "Kiểm định và test", "PR-AUC trên tập kiểm định (2011–2013) và test (2014–2017). Mô hình được chọn bằng kiểm định.",
      `<div class="table-wrap"><table class="t"><thead><tr><th>Mô hình</th><th class="num">Kiểm định</th><th class="num">Test</th><th class="num">ROC-AUC test</th><th class="num">Recall@5%</th></tr></thead><tbody>
      ${test.map(r => `<tr class="${r.model === d.deployed ? "hl" : ""}"><td class="nowrap" title="${esc(MODEL_VI[r.model] || "")}"><b>${code(r.model)}</b></td>
        <td class="num">${fmt.num(valid[r.model]?.["PR-AUC"])}</td><td class="num"><b>${fmt.num(r["PR-AUC"])}</b></td><td class="num">${fmt.num(r["ROC-AUC"])}</td><td class="num">${fmt.pct(r["Recall@5%"], 0)}</td></tr>`).join("")}</tbody></table></div>`,
      `Các mô hình GBDT đứng đầu ở cả hai tập. Thứ tự M1/M3 thì đảo ngược: M3 tốt hơn trên kiểm định (${fmt.num(valid[m3.model]?.["PR-AUC"])} so với ${fmt.num(valid[m1.model]?.["PR-AUC"])}) nhưng kém hơn trên test, thêm một dấu hiệu ESP theo ngành kém ổn định. B2 và M4 gần như ngang nhau trên kiểm định (${fmt.num(valid[d.deployed]?.["PR-AUC"])} và ${fmt.num(valid[test.find(r => r.model.startsWith("M4"))?.model]?.["PR-AUC"])}). Ứng dụng Risk Radar dùng B2 vì đơn giản hơn ở mức hiệu năng tương đương, và giải thích bằng ESP đi kèm.`)}
    ${section("4.3", "So sánh cặp (bootstrap ghép cặp)", "Chênh lệch trung bình, khoảng tin cậy 95% và p một phía, cùng các mẫu bootstrap cho mọi mô hình.",
      `<div class="toolbar" style="margin-bottom:10px"><label class="field">Mô hình tham chiếu<select id="ref">${refs.map(r => `<option ${r === st.ref ? "selected" : ""}>${esc(r)}</option>`).join("")}</select></label>
        <label class="field">Chỉ số<div class="seg" id="metric">${["PR-AUC", "ROC-AUC"].map(m => `<button data-m="${m}" class="${m === st.metric ? "on" : ""}">${m}</button>`).join("")}</div></label></div>
      <div id="paired"></div>`)}
  </div>

  <div class="grid g-2">
    ${section("4.4", "Phát hiện sớm", "Tỉ lệ DN phá sản đã bị cảnh báo khi còn cách năm nộp đơn 1, 2, 3 năm (ngưỡng chọn trên kiểm định, báo động giả ~10%).",
      lineChart({ xs: [1, 2, 3], fmtX: v => `${v} năm trước`, fmtY: v => fmt.pct(v, 0), yMin: 0, width: 600, height: 280, labelW: 150,
        series: pick.map((m, i) => ({ name: `${code(m)}`, color: COLORS[i], values: [1, 2, 3].map(y => d.lead.find(r => r.model === m && r.years_before === y)?.detection_rate) })) }),
      `Mọi mô hình đều phát hiện tốt hơn khi gần năm phá sản. Ở 3 năm trước, ${code(d.deployed)} vẫn bắt được ${fmt.pct(d.lead.find(r => r.model === d.deployed && r.years_before === 3)?.detection_rate, 0)} số ca.`)}
    ${section("4.5", "Ablation: bỏ từng thành phần", `PR-AUC test của M3 khi bỏ đi một thành phần. Đường vàng: phiên bản đầy đủ (${fmt.num(full["PR-AUC"])}).`,
      hbars({ rows: d.ablation.map(r => ({ label: ABL_VI[r.variant] || r.variant, value: r["PR-AUC"], bold: r.variant.startsWith("Full"),
        color: r.variant.startsWith("Full") ? "var(--accent)" : r["PR-AUC"] > full["PR-AUC"] ? "var(--c3)" : "var(--c2)",
        tip: `${ABL_VI[r.variant] || r.variant}\nPR-AUC ${fmt.num(r["PR-AUC"])} (${fmt.signed(r["PR-AUC"] - full["PR-AUC"])})\n${fmt.int(r.n_frequent)} mẫu phổ biến · ${fmt.num(r.mine_s, 1)} s · ${fmt.int(r.n_features)} đặc trưng`,
        sub: r.variant.startsWith("Full") ? fmt.num(r["PR-AUC"]) : fmt.signed(r["PR-AUC"] - full["PR-AUC"]) })),
        fmt: v => fmt.num(v, 2), width: 640, labelW: 300, rowH: 32, ref: full["PR-AUC"], refLabel: "đầy đủ" }),
      `Xanh lục: bỏ đi lại <b>tốt hơn</b>; cam: bỏ đi làm <b>kém hơn</b>. Thứ tự thời gian và shrinkage có ích; FDR gần như trung tính; ký hiệu theo ngành, khai phá theo ngành và lọc productive làm giảm hiệu năng dự báo trên dữ liệu này.`)}
  </div>

  ${section("4.6", "Bảng chỉ số đầy đủ (test)", "KS: thống kê Kolmogorov–Smirnov; Brier: sai số bình phương xác suất (càng thấp càng tốt); Lift@5%: precision ở top 5% chia tỉ lệ nền.",
    `<div class="table-wrap"><table class="t"><thead><tr><th>Mô hình</th>${["ROC-AUC", "PR-AUC", "KS", "Brier", "Recall@5%", "Precision@5%", "Lift@5%"].map(k => `<th class="num">${k}</th>`).join("")}</tr></thead><tbody>
    ${test.map(r => `<tr class="${r.model === d.deployed ? "hl" : ""}"><td><b>${esc(r.model)}</b></td>${["ROC-AUC", "PR-AUC", "KS", "Brier", "Recall@5%", "Precision@5%", "Lift@5%"].map(k => {
      const col = test.map(x => x[k]), top = k === "Brier" ? Math.min(...col) : Math.max(...col);
      return `<td class="num" style="${r[k] === top ? "font-weight:700;color:var(--accent)" : ""}">${k.includes("@5%") && k !== "Lift@5%" ? fmt.pct(r[k], 1) : fmt.num(r[k], k === "Brier" ? 4 : k === "Lift@5%" ? 1 : 3)}</td>`; }).join("")}</tr>`).join("")}</tbody></table></div>`)}
  </div>`;

  const drawPaired = () => {
    const rows = d.paired.filter(r => r.reference === st.ref && r.metric === st.metric).sort((a, b) => b.mean_diff - a.mean_diff);
    el.querySelector("#paired").innerHTML = hbars({ rows: rows.map(r => ({ label: `${code(st.ref)} − ${code(r.versus)}`, value: r.mean_diff, lo: r.lo, hi: r.hi, dot: true,
      color: r.lo > 0 ? "var(--ok)" : r.hi < 0 ? "var(--risk)" : "var(--text-3)", sub: `p=${fmt.num(r.p_one_sided, 3)}`,
      tip: `${st.ref} − ${r.versus}\n${st.metric}: ${fmt.signed(r.mean_diff)} [${fmt.num(r.lo)}; ${fmt.num(r.hi)}]\np một phía = ${fmt.num(r.p_one_sided, 3)}` })),
      fmt: v => fmt.signed(v, 2), width: 600, labelW: 140, rowH: 30, zero: true })
      + `<div class="table-wrap" style="margin-top:8px"><table class="t"><tbody>${rows.map(r => `<tr><td class="nowrap" title="${esc(MODEL_VI[r.versus] || r.versus)}"><b>${code(r.versus)}</b></td><td class="num">${fmt.signed(r.mean_diff)}</td><td class="num">${ci(r.lo, r.hi)}</td><td class="nowrap">${sig(r.lo, r.hi)}</td></tr>`).join("")}</tbody></table></div>`;
  };
  drawPaired();
  el.querySelector("#ref").onchange = e => { st.ref = e.target.value; drawPaired(); };
  el.querySelectorAll("#metric button").forEach(b => b.onclick = () => {
    st.metric = b.dataset.m; el.querySelectorAll("#metric button").forEach(x => x.classList.toggle("on", x === b)); drawPaired();
  });
}
