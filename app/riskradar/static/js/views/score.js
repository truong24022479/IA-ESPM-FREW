import { api, cached, esc, eventChip, fmt, ICON, RATIO_LABEL, setHeader, statusPill } from "../lib.js";
import { gauge } from "../charts.js";
import { signalsHTML } from "./firm.js";

const st = { industry: null, years: null, values: {}, preset: "stress" };

// a worked example following the strongest pattern shared by all industries in the US data:
// leverage rises ({LEV_up}), then market value / liabilities collapses ({MVL_lo}) and losses appear
const SCENARIO = {
  0: {},
  1: { leverage: m => m * 1.35, retained_to_assets: m => m - 0.3 },
  2: { leverage: m => m * 1.6, market_to_liab: m => m * 0.15, retained_to_assets: m => m - 0.7,
       roa: m => m - 0.15, net_margin: m => m - 0.2, ebitda_to_liab: m => m - 0.2 },
};

export default async function score(el) {
  const [s, r] = await Promise.all([cached("/api/summary"), cached("/api/ratios")]);
  setHeader("Chấm điểm doanh nghiệp mới", "Nhập tỷ số tài chính 2–4 năm gần nhất của một doanh nghiệp ngoài dữ liệu");
  st.years ??= s.years.slice(-3);
  st.industry ??= s.industries.includes("Other Manufacturing") ? "Other Manufacturing" : s.industries[0];
  const keys = r.ratios.map(x => x.key);
  const fill = preset => {
    st.preset = preset;
    const med = r.industry_medians[st.industry];
    st.values = {};
    st.years.forEach((y, i) => keys.forEach(k => {
      const m = med[k] ?? 0, f = preset === "stress" ? (SCENARIO[i] || {})[k] : undefined;
      st.values[`${y}|${k}`] = f === undefined ? m : f(m);
    }));
  };
  if (!Object.keys(st.values).length) fill(st.preset);

  el.innerHTML = `<div class="grid" style="grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);align-items:start">
    <div class="panel">
      <div class="panel-head"><div><h2>Báo cáo tài chính</h2><p class="hint">Mỗi tỷ số được so với doanh nghiệp cùng ngành, cùng năm trong dữ liệu.</p></div></div>
      <div class="toolbar" style="margin-bottom:18px">
        <label class="field">Ngành<select id="ind">${s.industries.map(i => `<option ${i === st.industry ? "selected" : ""}>${esc(i)}</option>`).join("")}</select></label>
        <label class="field">Năm gần nhất<input type="number" id="last" value="${st.years.at(-1)}" min="2000" max="2100" style="width:110px;min-width:0"></label>
        <label class="field">Số năm<div class="seg" id="n">${[2, 3, 4].map(n => `<button data-n="${n}" class="${n === st.years.length ? "on" : ""}">${n}</button>`).join("")}</div></label>
        <label class="field">Mẫu dữ liệu<div class="seg" id="preset"><button data-p="median" class="${st.preset === "median" ? "on" : ""}">Trung vị ngành</button><button data-p="stress" class="${st.preset === "stress" ? "on" : ""}" data-tip="Đòn bẩy tăng, rồi vốn hóa/nợ sụp và thua lỗ\nchuỗi tín hiệu chung mạnh nhất trên dữ liệu">Kịch bản xấu dần</button></div></label>
      </div>
      <div class="table-wrap" style="border:1px solid var(--line);border-radius:12px"><table class="t"><thead><tr><th>Tỷ số</th>${st.years.map(y => `<th class="num">${y}</th>`).join("")}</tr></thead>
      <tbody>${keys.map(k => `<tr><td class="small">${esc(RATIO_LABEL[k] || k)}</td>${st.years.map(y =>
        `<td class="num" style="padding:6px 10px"><input type="number" step="any" data-k="${y}|${k}" value="${+(+st.values[`${y}|${k}`]).toFixed(4)}" style="width:100px;min-width:0;text-align:right;padding:6px 9px"></td>`).join("")}</tr>`).join("")}</tbody></table></div>
      <div class="row between" style="margin-top:18px"><span class="faint small">Mô hình: GBDT trên tỷ số, độ trễ 2 năm và mức thay đổi 1 năm</span><button class="btn primary" id="go">Chấm điểm rủi ro</button></div>
    </div>
    <div class="panel compact" id="result" style="position:sticky;top:96px">
      <div class="empty" style="padding:70px 20px"><div style="font-size:15px;color:var(--text-2);font-weight:600">Chưa có kết quả</div>
        <div class="small" style="margin-top:6px">Chọn “Kịch bản xấu dần” rồi bấm Chấm điểm để xem một ví dụ.</div></div>
    </div>
  </div>`;

  const rerender = () => score(el);
  el.querySelector("#ind").onchange = e => { st.industry = e.target.value; fill(st.preset); rerender(); };
  const setYears = (n = st.years.length) => {
    const last = +el.querySelector("#last").value;
    st.years = Array.from({ length: n }, (_, i) => last - n + 1 + i); fill(st.preset); rerender();
  };
  el.querySelector("#last").onchange = () => setYears();
  el.querySelectorAll("#n button").forEach(b => b.onclick = () => setYears(+b.dataset.n));
  el.querySelectorAll("#preset button").forEach(b => b.onclick = () => { fill(b.dataset.p); rerender(); });
  el.querySelectorAll("input[data-k]").forEach(i => i.onchange = e => { st.values[e.target.dataset.k] = +e.target.value; });
  el.querySelector("#go").onclick = async () => {
    const out = el.querySelector("#result");
    out.innerHTML = `<div class="empty"><span class="spinner"></span></div>`;
    const body = { industry: st.industry, history: st.years.map(y => ({ year: y,
      ratios: Object.fromEntries(keys.map(k => [k, Number.isFinite(+st.values[`${y}|${k}`]) ? +st.values[`${y}|${k}`] : null])) })) };
    try {
      out.innerHTML = renderResult(await api("/api/score", { method: "POST", body: JSON.stringify(body) }));
    } catch (e) {
      out.innerHTML = `<div class="callout warn">${ICON.warn}<div>${esc(e.message)}</div></div>`;
    }
  };
  el.querySelector("#go").click();  // show a result straight away for the current inputs
}

function renderResult(r) {
  return `<div class="row between"><h2>Kết quả</h2>${statusPill(r.alarm)}</div>
    <div style="margin:10px 0 4px">${gauge({ value: r.probability, threshold: r.threshold, label: fmt.pct(r.probability), alarm: r.alarm, size: 240 })}</div>
    <p class="muted small" style="text-align:center;margin:0 0 18px">Ngưỡng cảnh báo ${fmt.pct(r.threshold)} · ${r.alarm
      ? `cao gấp ${fmt.num(r.probability / r.threshold, 1)} lần ngưỡng` : "dưới ngưỡng"}</p>
    <div class="eyebrow" style="margin-bottom:10px">Sự kiện so với ngành</div>
    ${r.timeline.map(t => `<div class="row" style="align-items:flex-start;padding:8px 0;border-bottom:1px solid var(--line)">
      <b class="tnum" style="width:44px">${t.year}</b><div class="row wrap" style="gap:6px;flex:1">${t.events.length ? t.events.map(eventChip).join("") : `<span class="faint small">không có sự kiện cực trị</span>`}</div></div>`).join("")}
    <div class="eyebrow" style="margin:22px 0 2px">Chuỗi tín hiệu khớp (${r.matched_patterns.length})</div>
    ${signalsHTML(r.matched_patterns.map(p => ({ ...p, gr: p.growth_rate, supp_pos: p.support_distressed, supp_neg: p.support_healthy })), { limit: 4 })}`;
}
