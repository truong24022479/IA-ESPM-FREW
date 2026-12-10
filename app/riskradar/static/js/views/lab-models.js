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
const VAR_VI = {
  main: "Chính",
  "winsor-train": "Winsorize chỉ trên train",
  strict: "Chặt: + chọn lại tham số sau purging",
  "purged-train": "Đối chứng: bỏ train 2009–2010",
};
const SHOW = ["B2 GBDT-Raw+Lags", "B3 GBDT-IndNorm+Lags", "M4 Hybrid (B4+IA-ESP)", "M1 G-ESP (CAEP)", "Pooled ESP-LR", "M3 IA-ESP-LR", "B1 Logit-Ratios"];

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
  const seeds = d.e8?.summary?.seeds || {};
  const seedCell = m => seeds[m] ? `${fmt.num(seeds[m].mean)} <span class="muted">± ${fmt.num(seeds[m].std)}</span>` : `<span class="muted" title="logistic/CAEP: không phụ thuộc seed">=</span>`;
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
      full ? `Ablation: bỏ khai phá theo ngành tăng PR-AUC lên ${fmt.num(d.ablation.find(r => r.variant.includes("per-industry"))["PR-AUC"])}; bỏ thứ tự thời gian giảm xuống ${fmt.num(d.ablation.find(r => r.variant.includes("sequence order"))["PR-AUC"])}. <b>Không chênh lệch nào có ý nghĩa</b> (CI 95% bootstrap ghép cặp đều chứa 0, mục 4.5): chưa có bằng chứng thứ tự thời gian giúp M3.` : "",
    ].filter(Boolean),
  })}

  ${section("4.1", "PR-AUC trên tập test, khoảng tin cậy 95%", `PR-AUC tính bằng Average Precision. Bootstrap theo doanh nghiệp. Xanh dương: mô hình triển khai; cam: mô hình dùng ESP; xám: mô hình chỉ dùng tỷ số.`,
    hbars({ rows: test.map(r => ({ label: `${code(r.model)} · ${MODEL_VI[r.model] || r.model}`, value: r["PR-AUC"], lo: r.ap_lo, hi: r.ap_hi, color: modelColor(r.model, d.deployed), bold: r.model === d.deployed })),
      fmt: v => fmt.num(v, 2), width: 1000, labelW: 330, rowH: 34, ref: te.rate, refLabel: "ngẫu nhiên" }),
    `Các khoảng tin cậy chồng lên nhau nhiều: với ${fmt.int(te.positives)} cửa sổ dương trên test, chênh lệch dưới khoảng 0,03 PR-AUC khó phân biệt với nhiễu. Vì vậy so sánh cặp có ghép cặp bootstrap (4.3) quan trọng hơn so thứ hạng.`)}

  <div class="grid g-2">
    ${section("4.2", "Kiểm định và test", "PR-AUC trên tập kiểm định (2011–2013) và test (2014–2017). Mô hình được chọn bằng kiểm định. Cột “10 seed”: GBDT dao động theo seed (early stopping), nên cho thêm trung bình ± độ lệch chuẩn qua 10 seed; “=” là mô hình không phụ thuộc seed.",
      `<div class="table-wrap"><table class="t"><thead><tr><th>Mô hình</th><th class="num">Kiểm định</th><th class="num">Test</th><th class="num" title="Trung bình ± độ lệch chuẩn qua 10 seed (E8c)">10 seed</th><th class="num" title="ROC-AUC trên tập test">ROC test</th><th class="num" title="Tỉ lệ cửa sổ dương (phá sản trong 2 năm tới) nằm trong 5% DN rủi ro nhất (test)">Recall@5%</th></tr></thead><tbody>
      ${test.map(r => `<tr class="${r.model === d.deployed ? "hl" : ""}"><td class="nowrap" title="${esc(MODEL_VI[r.model] || "")}"><b>${code(r.model)}</b></td>
        <td class="num">${fmt.num(valid[r.model]?.["PR-AUC"])}</td><td class="num"><b>${fmt.num(r["PR-AUC"])}</b></td><td class="num nowrap">${seedCell(r.model)}</td><td class="num">${fmt.num(r["ROC-AUC"])}</td><td class="num">${fmt.pct(r["Recall@5%"], 0)}</td></tr>`).join("")}</tbody></table></div>`,
      `Các mô hình GBDT đứng đầu ở cả hai tập. Thứ tự M1/M3 thì đảo ngược: M3 tốt hơn trên kiểm định (${fmt.num(valid[m3.model]?.["PR-AUC"])} so với ${fmt.num(valid[m1.model]?.["PR-AUC"])}) nhưng kém hơn trên test, thêm một dấu hiệu ESP theo ngành kém ổn định. B2 và M4 gần như ngang nhau trên kiểm định (${fmt.num(valid[d.deployed]?.["PR-AUC"])} và ${fmt.num(valid[test.find(r => r.model.startsWith("M4"))?.model]?.["PR-AUC"])}). Ứng dụng Risk Radar dùng B2 vì đơn giản hơn ở mức hiệu năng tương đương trên validation, và hiển thị các ESP khớp như tín hiệu liên quan (B2 không dùng chúng làm đầu vào).`)}
    ${section("4.3", "So sánh cặp (bootstrap ghép cặp)", "Chênh lệch điểm trên toàn tập test (Δ, như trong báo cáo) và CI 95% bootstrap ghép cặp theo doanh nghiệp. Số bên phải: tỉ lệ lần bootstrap có chênh lệch ≤ 0 (mô tả, không phải p-value đã hiệu chuẩn; p hoán vị ở mục 4.9).",
      `<div class="toolbar" style="margin-bottom:10px"><label class="field">Mô hình tham chiếu<select id="ref">${refs.map(r => `<option ${r === st.ref ? "selected" : ""}>${esc(r)}</option>`).join("")}</select></label>
        <label class="field">Chỉ số<div class="seg" id="metric">${["PR-AUC", "ROC-AUC"].map(m => `<button data-m="${m}" class="${m === st.metric ? "on" : ""}">${m}</button>`).join("")}</div></label></div>
      <div id="paired"></div>`)}
  </div>

  <div class="grid g-2">
    ${section("4.4", "Phát hiện sớm", "Tỉ lệ cửa sổ có cảnh báo ở đúng mốc 1, 2, 3 năm trước năm nộp đơn (ngưỡng chọn trên kiểm định ở báo động giả 10%). Mô hình học với h = 2, nên mốc 3 năm là quan sát thêm.",
      lineChart({ xs: [1, 2, 3], fmtX: v => `${v} năm trước`, fmtY: v => fmt.pct(v, 0), yMin: 0, width: 600, height: 280, labelW: 150,
        series: pick.map((m, i) => ({ name: `${code(m)}`, color: COLORS[i], values: [1, 2, 3].map(y => d.lead.find(r => r.model === m && r.years_before === y)?.detection_rate) })) }),
      `Mọi mô hình đều phát hiện tốt hơn khi gần năm phá sản. Ở 3 năm trước, ${code(d.deployed)} vẫn bắt được ${fmt.pct(d.lead.find(r => r.model === d.deployed && r.years_before === 3)?.detection_rate, 0)} số ca.`)}
    ${section("4.5", "Ablation: bỏ từng thành phần", `PR-AUC test của M3 khi bỏ đi một thành phần. Đường dọc: phiên bản đầy đủ (${fmt.num(full["PR-AUC"])}). Bảng dưới: Δ so với bản đầy đủ và CI 95% bootstrap ghép cặp theo doanh nghiệp (E11b).`,
      hbars({ rows: d.ablation.map(r => ({ label: ABL_VI[r.variant] || r.variant, value: r["PR-AUC"], bold: r.variant.startsWith("Full"),
        color: r.variant.startsWith("Full") ? "var(--accent)" : r["PR-AUC"] > full["PR-AUC"] ? "var(--c3)" : "var(--c2)",
        tip: `${ABL_VI[r.variant] || r.variant}\nPR-AUC ${fmt.num(r["PR-AUC"])} (${fmt.signed(r["PR-AUC"] - full["PR-AUC"])})\n${fmt.int(r.n_frequent)} mẫu phổ biến · ${fmt.num(r.mine_s, 1)} s · ${fmt.int(r.n_features)} đặc trưng`,
        sub: r.variant.startsWith("Full") ? fmt.num(r["PR-AUC"]) : fmt.signed(r["PR-AUC"] - full["PR-AUC"]) })),
        fmt: v => fmt.num(v, 2), width: 640, labelW: 300, rowH: 32, ref: full["PR-AUC"], refLabel: "đầy đủ" })
      + ((d.ablation_ci || []).length ? `<div class="table-wrap" style="margin-top:8px"><table class="t"><thead><tr><th>Bỏ thành phần</th><th class="num">Δ PR-AUC</th><th class="num">CI 95%</th></tr></thead><tbody>${d.ablation_ci.map(c => `<tr><td class="small">${esc(ABL_VI[c.variant] || c.variant)}</td><td class="num">${fmt.signed(c.diff)}</td><td class="num nowrap">[${fmt.signed(c.lo)}; ${fmt.signed(c.hi)}]</td></tr>`).join("")}</tbody></table></div>` : ""),
      `Xanh lục: bỏ đi thì PR-AUC <b>tăng</b>; cam: bỏ đi thì <b>giảm</b>. Không thay đổi nào có ý nghĩa ở mức 95%: mọi CI đều chứa 0. Về hướng, ba thành phần nhận biết ngành và lọc productive có hướng gây hại, co Bayes và thứ tự thời gian có hướng có ích; FDR gần như không đổi gì.`)}
  </div>

  ${e8Sections(d.e8)}

  ${permSection(d.e10a)}

  ${section("4.10", "Bảng chỉ số đầy đủ (test)", "KS: thống kê Kolmogorov–Smirnov; Brier: sai số bình phương xác suất (càng thấp càng tốt); Lift@5%: precision ở top 5% chia tỉ lệ nền.",
    `<div class="table-wrap"><table class="t"><thead><tr><th>Mô hình</th>${["ROC-AUC", "PR-AUC", "KS", "Brier", "Recall@5%", "Precision@5%", "Lift@5%"].map(k => `<th class="num">${k}</th>`).join("")}</tr></thead><tbody>
    ${test.map(r => `<tr class="${r.model === d.deployed ? "hl" : ""}"><td><b>${esc(r.model)}</b></td>${["ROC-AUC", "PR-AUC", "KS", "Brier", "Recall@5%", "Precision@5%", "Lift@5%"].map(k => {
      const col = test.map(x => x[k]), top = k === "Brier" ? Math.min(...col) : Math.max(...col);
      return `<td class="num" style="${r[k] === top ? "font-weight:700;color:var(--accent)" : ""}">${k.includes("@5%") && k !== "Lift@5%" ? fmt.pct(r[k], 1) : fmt.num(r[k], k === "Brier" ? 4 : k === "Lift@5%" ? 1 : 3)}</td>`; }).join("")}</tr>`).join("")}</tbody></table></div>`)}
  </div>`;

  const drawPaired = () => {
    const score = Object.fromEntries(d.test.map(r => [r.model, r[st.metric]]));
    const rows = d.paired.filter(r => r.reference === st.ref && r.metric === st.metric)
      .map(r => ({ ...r, mean_diff: score[r.reference] != null && score[r.versus] != null ? score[r.reference] - score[r.versus] : r.mean_diff }))
      .sort((a, b) => b.mean_diff - a.mean_diff);
    el.querySelector("#paired").innerHTML = hbars({ rows: rows.map(r => ({ label: `${code(st.ref)} − ${code(r.versus)}`, value: r.mean_diff, lo: r.lo, hi: r.hi, dot: true,
      color: r.lo > 0 ? "var(--ok)" : r.hi < 0 ? "var(--risk)" : "var(--text-3)", sub: `≤0: ${fmt.num(r.p_one_sided, 3)}`,
      tip: `${st.ref} − ${r.versus}\n${st.metric}: ${fmt.signed(r.mean_diff)} [${fmt.num(r.lo)}; ${fmt.num(r.hi)}]\ntỉ lệ bootstrap ≤ 0: ${fmt.num(r.p_one_sided, 3)}` })),
      fmt: v => fmt.signed(v, 2), width: 600, labelW: 140, rowH: 30, zero: true })
      + `<div class="table-wrap" style="margin-top:8px"><table class="t"><tbody>${rows.map(r => `<tr><td class="nowrap" title="${esc(MODEL_VI[r.versus] || r.versus)}"><b>${code(r.versus)}</b></td><td class="num">${fmt.signed(r.mean_diff)}</td><td class="num">${ci(r.lo, r.hi)}</td><td class="nowrap">${sig(r.lo, r.hi)}</td></tr>`).join("")}</tbody></table></div>`;
  };
  drawPaired();
  el.querySelector("#ref").onchange = e => { st.ref = e.target.value; drawPaired(); };
  el.querySelectorAll("#metric button").forEach(b => b.onclick = () => {
    st.metric = b.dataset.m; el.querySelectorAll("#metric button").forEach(x => x.classList.toggle("on", x === b)); drawPaired();
  });
}

// E10a: firm-level permutation test with Holm adjustment (4.9)
function permSection(rows) {
  if (!rows?.length) return "";
  const pairs = [...new Set(rows.map(r => `${r.a}|${r.b}`))];
  const get = (pr, pair) => rows.find(r => r.protocol === pr && `${r.a}|${r.b}` === pair);
  const cell = r => r ? `<td class="num">${fmt.signed(r.diff)}</td><td class="num" style="${r.p_holm < 0.05 ? "font-weight:700;color:var(--accent)" : ""}">${fmtP(r.p_two_sided)} <span class="muted">(${fmtP(r.p_holm)})</span></td>` : "<td></td><td></td>";
  return section("4.9", "E10a · Kiểm định hoán vị theo doanh nghiệp", "Với mỗi doanh nghiệp test, tráo điểm (đã đổi thành hạng) của hai mô hình với xác suất 1/2, cả cụm cửa sổ cùng tráo; 5.000 lần. p hai phía, trong ngoặc là p sau hiệu chỉnh Holm cho 7 so sánh của mỗi giao thức. Đậm: còn có ý nghĩa sau hiệu chỉnh.",
    `<div class="table-wrap"><table class="t"><thead><tr><th>So sánh</th><th class="num">Chính: Δ</th><th class="num">p (Holm)</th><th class="num">Chặt (E8): Δ</th><th class="num">p (Holm)</th></tr></thead><tbody>
      ${pairs.map(pair => { const [a, b] = pair.split("|"); return `<tr><td class="nowrap" title="${esc(a)} − ${esc(b)}"><b>${code(a)} − ${code(b)}</b></td>${cell(get("main", pair))}${cell(get("strict", pair))}</tr>`; }).join("")}
    </tbody></table></div>`,
    `Hoán vị và bootstrap cho cùng bức tranh. Kết luận vững nhất là mẫu tuần tự gộp vượt logistic (M1 − B1, có ý nghĩa ở cả hai giao thức sau hiệu chỉnh). Khai phá theo ngành kém khai phá gộp ở mọi so sánh; ở giao thức chính từng so sánh riêng lẻ chưa qua hiệu chỉnh đa so sánh, ở giao thức chặt M3 − Pooled qua. Các GBDT không khác nhau có ý nghĩa.`);
}
const fmtP = p => p < 0.001 ? "< 0,001" : fmt.num(p, p < 0.1 ? 3 : 2);

// E8: protocol variants (4.6), new firms (4.7), seed sensitivity (4.8)
function e8Sections(e8) {
  if (!e8?.protocol) return "";
  const vars = [...new Set(e8.protocol.map(r => r.variant))];
  const pr = (v, m) => e8.protocol.find(r => r.variant === v && r.model === m);
  const setup = Object.fromEntries((e8.setup || []).map(r => [r.variant, r]));
  const pd = (v, m) => (e8.paired || []).find(r => r.variant === v && r.versus === m);
  const sp = e8.summary?.strict_params || {};
  const groups = [...new Set((e8.unseen || []).map(r => r.group))];
  const un = (g, m) => (e8.unseen || []).find(r => r.group === g && r.model === m);
  const seeds = e8.summary?.seeds || {};
  const newB2 = un("new firms", "B2 GBDT-Raw+Lags"), oldB2 = un("seen in training", "B2 GBDT-Raw+Lags");
  return `
  ${section("4.6", "E8 · Kiểm tra giao thức đánh giá", "Cùng tập test, chạy lại cả 9 mô hình với hai sửa đổi: ngưỡng winsorize chỉ tính trên các năm train; khi chọn W, ρ, top_k chỉ dùng cửa sổ có nhãn đã biết trước cuối năm của tập (purging). Không sửa lần chạy chính.",
    `<div class="table-wrap"><table class="t"><thead><tr><th>Mô hình</th>${vars.map(v => `<th class="num">${esc(VAR_VI[v] || v)}</th>`).join("")}</tr></thead><tbody>
      ${SHOW.map(m => `<tr><td class="nowrap" title="${esc(MODEL_VI[m] || m)}"><b>${code(m)}</b></td>${vars.map(v => `<td class="num">${fmt.num(pr(v, m)?.["PR-AUC"])}</td>`).join("")}</tr>`).join("")}
      <tr><td class="nowrap" title="Trung bình chênh lệch bootstrap; báo cáo ghi chênh lệch điểm">M3 − Pooled (TB bootstrap)</td>${vars.map(v => { const r = pd(v, "Pooled ESP-LR"); return `<td class="num small">${r ? `${fmt.signed(r.mean_diff)}<br>${ci(r.lo, r.hi)}` : "–"}</td>`; }).join("")}</tr>
      <tr><td class="nowrap faint">W · cửa sổ train</td>${vars.map(v => `<td class="num faint small">W = ${setup[v]?.window ?? "–"} · ${fmt.int(setup[v]?.train_windows)}</td>`).join("")}</tr>
    </tbody></table></div>`,
    `Winsorize dùng năm tương lai gần như không ảnh hưởng (mọi mô hình đổi dưới 0,005, trừ M4 nằm trong dao động seed). Purging khi chọn tham số chỉ còn năm 2011 để kiểm định và chọn W = ${sp.window ?? "–"} thay vì 3; với lựa chọn này các mô hình mẫu trên test thấp hơn khoảng 0,03, nghĩa là con số chính của chúng có hưởng lợi một phần từ việc chọn W. Hướng kết luận giữ nguyên: khai phá theo ngành kém khai phá gộp (có ý nghĩa ở cả ba biến thể mới), M1 vẫn gần gấp đôi logistic, họ GBDT vẫn đứng đầu; riêng M3 − B1 không còn có ý nghĩa. Đối chứng cuối cho thấy bỏ dữ liệu train gần nhất chỉ làm mất thông tin, nên mô hình cuối không cần purging (nhãn train kết thúc năm 2012, trước năm test đầu tiên).`)}

  <div class="grid g-2">
    ${groups.length ? section("4.7", "E8b · Doanh nghiệp chưa từng gặp", `Test tách theo doanh nghiệp đã có cửa sổ train hay chưa (giao thức chính). DN mới: ${fmt.int(newB2?.firms)} doanh nghiệp, ${fmt.int(newB2?.failures)} cửa sổ dương, tỉ lệ ${fmt.pct(newB2?.base_rate)}.`,
      `<div class="table-wrap"><table class="t"><thead><tr><th>Mô hình</th>${groups.map(g => `<th class="num">${g.startsWith("new") ? "DN mới" : "DN đã có lịch sử"}</th>`).join("")}</tr></thead><tbody>
        ${SHOW.map(m => `<tr><td class="nowrap"><b>${code(m)}</b></td>${groups.map(g => { const r = un(g, m); return `<td class="num">${fmt.num(r?.["PR-AUC"])}<div class="faint small">${r ? ci(r.ap_lo, r.ap_hi) : ""}</div></td>`; }).join("")}</tr>`).join("")}
      </tbody></table></div>`,
      `Mọi mô hình yếu hơn trên doanh nghiệp mới (B2 ${fmt.num(newB2?.["PR-AUC"])} so với ${fmt.num(oldB2?.["PR-AUC"])}), nhưng B2 vẫn đứng đầu; trên doanh nghiệp mới, M1 thuần mẫu đứng thứ hai. Đây là giới hạn cần nói khi áp dụng cho công ty mới niêm yết.`) : ""}
    ${Object.keys(seeds).length ? section("4.8", "E8c · Dao động theo seed của GBDT", "Các mô hình GBDT dùng early stopping trên 10% dữ liệu train lấy ngẫu nhiên, nên PR-AUC test đổi theo seed. 10 seed, giao thức chính. Mô hình mẫu là logistic/CAEP, không phụ thuộc seed.",
      hbars({ rows: Object.entries(seeds).sort((a, b) => b[1].mean - a[1].mean).map(([m, r]) => ({ label: `${code(m)} · ${MODEL_VI[m] || m}`, value: r.mean, lo: r.min, hi: r.max, color: "var(--bar-neutral)",
        sub: `${fmt.num(r.mean)} ± ${fmt.num(r.std)}`, tip: `${m}\ntrung bình ${fmt.num(r.mean)} · độ lệch chuẩn ${fmt.num(r.std)}\nthấp nhất ${fmt.num(r.min)} · cao nhất ${fmt.num(r.max)}` })),
        fmt: v => fmt.num(v, 2), width: 600, labelW: 260, rowH: 34, min: 0 }),
      `Thanh: trung bình; vạch: thấp nhất–cao nhất. B2 vẫn cao nhất về trung bình; con số ở bảng chính là seed 42. Chênh lệch giữa các GBDT dưới khoảng 0,02 nằm trong dao động này.`) : ""}
  </div>`;
}
