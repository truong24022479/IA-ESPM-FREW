import { cached, esc, eventChip, eventTitle, fmt, RATIO_LABEL, setHeader } from "../lib.js";
import { dumbbell, hbars, stackedBars } from "../charts.js";
import { labHero, section } from "./lab-common.js";

const st = { ratio: "leverage" };

export default async function labData(el) {
  const d = await cached("/api/lab/data");
  setHeader("Lab · Dữ liệu & ký hiệu hóa", "Từ bảng tỷ số tài chính đến chuỗi sự kiện có thể khai phá");
  const tr = d.split.find(s => s.split === "train"), va = d.split.find(s => s.split === "valid"), te = d.split.find(s => s.split === "test");
  const top = d.items.slice(0, 14);
  const peak = [...d.by_year].sort((a, b) => b.filings - a.filings).slice(0, 2).sort((a, b) => a.year - b.year);
  const ex = d.example;
  const exRows = ex ? ex.rows.filter(r => Object.values(r.ratios).some(v => v != null)) : [];
  const W = d.window, last = exRows.at(-1);
  const win = exRows.slice(-W);

  el.innerHTML = `<div class="stack">
  ${labHero("data", {
    question: `Một tỷ số chỉ "xấu" khi so với doanh nghiệp cùng ngành. Làm sao biến bảng ${fmt.int(d.n_firm_years)} dòng tỷ số thành chuỗi sự kiện rời rạc mà thuật toán khai phá chuỗi xử lý được, mà không làm mất ngữ cảnh ngành?`,
    kpis: [
      { label: "Doanh nghiệp", value: fmt.int(d.n_firms), foot: `${d.years[0]}–${d.years[1]}, NYSE/NASDAQ` },
      { label: "Dòng DN-năm", value: fmt.int(d.n_firm_years), foot: `${d.ratios.length} tỷ số tài chính` },
      { label: "Ca nộp đơn phá sản", value: fmt.int(d.n_filings), foot: `${fmt.pct(d.n_filings / d.n_firms)} số doanh nghiệp` },
      { label: "Từ vựng sự kiện", value: d.n_items, foot: `${d.ratios.length} tỷ số × {thấp, cao, giảm, tăng}` },
    ],
    findings: [
      `Dữ liệu mất cân bằng nặng: chỉ ${fmt.pct(tr.rate)} cửa sổ huấn luyện có nhãn dương, nên mọi đánh giá dùng PR-AUC thay cho độ chính xác.`,
      `Cùng một mức đòn bẩy có thể là "cao" ở ngành này nhưng bình thường ở ngành khác (mục 1.3), nên ngưỡng sự kiện được tính theo từng ngành-năm.`,
      `Sự kiện mạnh nhất trước khi phá sản là <b>${esc(d.items[0].item)}</b> (${esc(eventTitle(d.items[0].item))}): xuất hiện ở ${fmt.pct(d.items[0].pre, 0)} DN-năm trước phá sản so với ${fmt.pct(d.items[0].healthy, 0)} ở DN bình thường.`,
    ],
  })}

  <div class="grid g-main">
    ${section("1.1", "Phá sản theo năm", `Số doanh nghiệp nộp đơn phá sản lần đầu trong mỗi năm. Đỉnh: ${peak.map(r => `${r.year} (${r.filings} ca)`).join(", ")}, quanh khủng hoảng tài chính 2008.`,
      stackedBars({ cats: d.by_year.map(r => r.year), width: 700, height: 240, fmt: v => fmt.int(v),
        series: [{ name: "Nộp đơn phá sản", color: "var(--risk)", values: d.by_year.map(r => r.filings) }] }),
      `Số ca không đều theo thời gian, nên tập huấn luyện, kiểm định và test được chia theo năm (≤ ${d.train_end}, ${d.train_end + 1}–${d.valid_end}, sau ${d.valid_end}) chứ không chia ngẫu nhiên, tránh để mô hình nhìn thấy tương lai.`)}
    ${section("1.2", "Chia tập theo thời gian", `Mỗi cửa sổ là ${W} năm báo cáo liên tiếp của một DN; nhãn = nộp đơn trong ${d.horizon} năm sau năm cuối cửa sổ.`,
      `<div class="split-bars">${d.split.sort((a, b) => ["train", "valid", "test"].indexOf(a.split) - ["train", "valid", "test"].indexOf(b.split)).map(s => `
        <div class="split-row"><div><b>${{ train: "Huấn luyện", valid: "Kiểm định", test: "Test" }[s.split]}</b><div class="faint small">${s.split === "train" ? `≤ ${d.train_end}` : s.split === "valid" ? `${d.train_end + 1}–${d.valid_end}` : `${d.valid_end + 1}–2017`}</div></div>
          <div><div class="meter" style="height:10px"><i style="width:${s.windows / tr.windows * 100}%;background:var(--${s.split === "test" ? "accent" : s.split === "valid" ? "warn" : "bar-neutral"})"></i></div>
          <div class="small" style="margin-top:6px"><b class="tnum">${fmt.int(s.windows)}</b> cửa sổ · <b class="tnum" style="color:var(--risk)">${fmt.int(s.positives)}</b> dương (${fmt.pct(s.rate)})</div></div></div>`).join("")}</div>`,
      `Ngưỡng cảnh báo và mọi siêu tham số (W, ρ, top-k) được chọn trên tập kiểm định; tập test (${fmt.int(te.windows)} cửa sổ) chỉ dùng một lần để báo cáo.`)}
  </div>

  ${section("1.3", "Vì sao phải ký hiệu hóa theo ngành", `Phân vị ${fmt.int(d.low_q * 100)} (xanh) và ${fmt.int(d.high_q * 100)} (đỏ) của một tỷ số trong từng ngành. Sự kiện <span class="mono">_lo</span>/<span class="mono">_hi</span> nghĩa là nằm ngoài khoảng này so với DN cùng ngành, cùng năm (nhóm nhỏ hơn ${d.min_peer_group} DN thì so với cả năm).`,
    `<div class="toolbar" style="margin-bottom:10px"><label class="field">Tỷ số<select id="ratio">${d.ratios.map(r => `<option value="${r}" ${r === st.ratio ? "selected" : ""}>${esc(RATIO_LABEL[r] || r)} (${d.codes[r]})</option>`).join("")}</select></label>
      <div class="legend"><span><i style="background:var(--info)"></i>P${fmt.int(d.low_q * 100)}: dưới mức này là ${"<span class=mono>_lo</span>"}</span><span><i style="background:var(--risk)"></i>P${fmt.int(d.high_q * 100)}: trên mức này là ${"<span class=mono>_hi</span>"}</span></div></div>
    <div id="thr"></div>`,
    `<span id="thr-note"></span>`)}

  <div class="grid g-2">
    ${section("1.4", "Sự kiện nào xuất hiện trước phá sản?", `Tỉ lệ DN-năm có sự kiện, trong ${d.horizon} năm trước khi nộp đơn (đỏ) so với DN không bao giờ phá sản (xám). Sắp theo lift.`,
      dumbbell({ rows: top.map(r => ({ label: `${r.item} · ${eventTitle(r.item).split(" (")[0]}`, a: r.healthy, b: r.pre, sub: `×${fmt.num(r.lift, 1)}`,
        tip: `${r.item}: ${eventTitle(r.item)}\nTrước phá sản: ${fmt.pct(r.pre)}\nDN bình thường: ${fmt.pct(r.healthy)}\nLift ×${fmt.num(r.lift, 2)}` })),
        fmt: v => fmt.pct(v, 0), width: 640, labelW: 250, colors: ["var(--bar-neutral)", "var(--risk)"], names: ["DN bình thường", "Trước phá sản"] }),
      `Từng sự kiện đơn lẻ chỉ có lift khoảng ×2–3,5 và xuất hiện cả ở DN khỏe mạnh. Đây là lý do cần <b>chuỗi</b> sự kiện: tổ hợp theo thời gian (vd. đòn bẩy tăng rồi vốn hóa sụp) đặc hiệu hơn nhiều (chương 3).`)}
    ${section("1.5", "Thiếu dữ liệu theo tỷ số", "Tỉ lệ DN-năm thiếu giá trị. Giá trị thiếu không sinh sự kiện, nên không bị điền giả.",
      hbars({ rows: d.ratios.map(r => ({ label: `${RATIO_LABEL[r] || r}`, value: d.missing[r], color: d.missing[r] > .05 ? "var(--warn)" : "var(--bar-neutral)" })).sort((a, b) => b.value - a.value),
        fmt: v => fmt.pct(v, 1), width: 560, labelW: 220, rowH: 26 }),
      `Tăng trưởng doanh thu thiếu nhiều nhất vì năm đầu tiên của mỗi DN không có năm trước để so. Các tỷ số còn lại thiếu dưới 1%.`)}
  </div>

  ${ex ? section("1.6", `Ví dụ: doanh nghiệp ${esc(ex.firm_id)} từ tỷ số đến chuỗi`, `${esc(ex.industry)} · nộp đơn phá sản năm ${ex.distress_year ?? "–"}. Mỗi năm, tỷ số được xếp hạng trong ngành-năm; hạng cực trị trở thành sự kiện.`,
    `<div class="table-wrap"><table class="t"><thead><tr><th>Năm</th>${["roa", "leverage", "market_to_liab"].map(k => `<th class="num">${esc(RATIO_LABEL[k] || k)}</th>`).join("")}<th>Sự kiện (itemset)</th></tr></thead>
      <tbody>${exRows.map(r => `<tr class="${win.includes(r) ? "hl" : ""}"><td class="tnum"><b>${r.year}</b></td>${["roa", "leverage", "market_to_liab"].map(k => `<td class="num tnum">${fmt.num(r.ratios[k], 2)}</td>`).join("")}
        <td><div class="row wrap" style="gap:5px">${r.events.length ? r.events.map(eventChip).join("") : `<span class="faint small">∅</span>`}</div></td></tr>`).join("")}</tbody></table></div>
    <div class="seq-box"><div class="eyebrow" style="margin-bottom:8px">Chuỗi cửa sổ W = ${W} tại năm quan sát ${last.year}</div>
      <div class="mono seq">⟨ ${win.map(r => `<span class="itemset">{${r.events.join(", ") || "∅"}}</span>`).join(`<span class="faint"> , </span>`)} ⟩</div>
      <div class="faint small" style="margin-top:8px">Nhãn: ${ex.distress_year && ex.distress_year - last.year <= d.horizon && ex.distress_year > last.year ? `<b style="color:var(--risk)">1</b> (nộp đơn năm ${ex.distress_year}, trong ${d.horizon} năm)` : "0"}. Tập huấn luyện có ${fmt.int(tr.windows)} chuỗi như vậy.</div></div>`,
    `Một cửa sổ là một <b>chuỗi các itemset</b>, đúng dạng đầu vào của khai phá mẫu tuần tự (Agrawal & Srikant 1995). Các năm trước phá sản tích lũy dần sự kiện xấu: lỗ (<span class="mono">ROA_lo</span>), đòn bẩy tăng (<span class="mono">LEV_up</span>), vốn hóa/nợ thấp (<span class="mono">MVL_lo</span>).`) : ""}

  ${section("1.7", "Quy mô theo ngành", "Số DN, DN-năm và ca phá sản trong 10 ngành.",
    `<div class="table-wrap"><table class="t"><thead><tr><th>Ngành</th><th class="num">DN</th><th class="num">DN-năm</th><th class="num">Phá sản</th><th style="width:30%">Tỉ lệ phá sản</th></tr></thead><tbody>
    ${[...d.by_industry].sort((a, b) => b.filing_rate - a.filing_rate).map(r => `<tr><td>${esc(r.industry)}</td><td class="num">${fmt.int(r.firms)}</td><td class="num">${fmt.int(r.firm_years)}</td><td class="num">${fmt.int(r.filings)}</td>
      <td><div class="row" style="gap:10px"><div class="meter risk" style="flex:1"><i style="width:${r.filing_rate / Math.max(...d.by_industry.map(x => x.filing_rate)) * 100}%"></i></div><span class="tnum small" style="width:48px;text-align:right">${fmt.pct(r.filing_rate)}</span></div></td></tr>`).join("")}</tbody></table></div>`,
    `Tỉ lệ phá sản chênh nhau nhiều lần giữa các ngành và có ngành chỉ vài chục cửa sổ dương huấn luyện. Điều này vừa là lý do để khai phá theo ngành, vừa là rủi ro: tầng nhỏ cho ước lượng nhiễu (xem shrinkage ở chương 3 và E1, E3, E4 ở chương 5).`)}
  </div>`;

  const drawThr = () => {
    const rows = d.thresholds.filter(t => t.ratio === st.ratio).sort((a, b) => b.hi - a.hi);
    el.querySelector("#thr").innerHTML = dumbbell({ rows: rows.map(r => ({ label: r.industry, a: r.lo, b: r.hi, sub: fmt.num(r.hi, 2) })),
      fmt: v => fmt.num(v, Math.abs(v) >= 10 ? 0 : 2), width: 900, labelW: 210, names: [`P${d.low_q * 100}`, `P${d.high_q * 100}`] });
    const hi = rows[0], lo = rows.at(-1), code = d.codes[st.ratio];
    el.querySelector("#thr-note").innerHTML = `Ngưỡng P${d.high_q * 100} của ${esc(RATIO_LABEL[st.ratio] || st.ratio)} là ${fmt.num(hi.hi, 2)} ở ${esc(hi.industry)} nhưng chỉ ${fmt.num(lo.hi, 2)} ở ${esc(lo.industry)}. Nếu dùng một ngưỡng chung cho cả thị trường, DN của ngành có mức cao tự nhiên sẽ thường xuyên bị gắn <span class="mono">${code}_hi</span>, còn ngành có mức thấp gần như không bao giờ: sự kiện khi đó đo <i>ngành</i> nhiều hơn đo rủi ro của doanh nghiệp. Notebook 01 định lượng điều này bằng tỉ lệ DN-năm mang <span class="mono">LEV_hi</span> theo hai cách xếp hạng.`;
  };
  drawThr();
  // the note is computed from the thresholds of the ratio on screen
  el.querySelector("#ratio").onchange = e => { st.ratio = e.target.value; drawThr(); };
}
