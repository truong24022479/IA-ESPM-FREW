import { api, bindRows, cached, esc, fmt, riskBar, setHeader, statusPill, table } from "../lib.js";
import { splitPill } from "./overview.js";

const st = { year: null, industry: "", onlyAlarms: false };

export default async function monitor(el) {
  const s = await cached("/api/summary");
  const handoff = sessionStorage.getItem("monitor");  // from a click on the overview page
  if (handoff) { Object.assign(st, JSON.parse(handoff)); sessionStorage.removeItem("monitor"); }
  st.year ??= s.years.at(-1);
  setHeader("Danh sách cảnh báo", "Doanh nghiệp xếp theo xác suất nộp đơn phá sản trong 2 năm tới");

  el.innerHTML = `<div class="stack">
  <div class="row between wrap">
    <div class="toolbar">
      <label class="field">Năm quan sát<select id="year">${[...s.years].reverse().map(y => `<option ${y === st.year ? "selected" : ""}>${y}</option>`).join("")}</select></label>
      <label class="field">Ngành<select id="ind"><option value="">Tất cả ngành</option>${s.industries.map(i => `<option ${i === st.industry ? "selected" : ""}>${esc(i)}</option>`).join("")}</select></label>
      <label class="field">Hiển thị<div class="seg" id="mode"><button data-v="0" class="${st.onlyAlarms ? "" : "on"}">Top 200</button><button data-v="1" class="${st.onlyAlarms ? "on" : ""}">Chỉ DN bị cảnh báo</button></div></label>
    </div>
    <div id="split"></div>
  </div>
  <div class="grid g-4" id="kpis"></div>
  <div class="panel flush">
    <div class="panel-head"><div><h2 id="wl-title">Danh sách</h2><p class="hint">Bấm một dòng để xem hồ sơ, đường rủi ro và các tín hiệu giải thích. Vạch trên thanh là ngưỡng cảnh báo.</p></div></div>
    <div id="wl"><div class="empty"><span class="spinner"></span></div></div>
  </div></div>`;

  const load = async () => {
    const q = new URLSearchParams({ year: st.year, limit: 1000 });
    if (st.industry) q.set("industry", st.industry);
    const w = await api(`/api/watchlist?${q}`);
    const items = st.onlyAlarms ? w.items.filter(r => r.alarm) : w.items.slice(0, 200);
    const alarmed = w.items.filter(r => r.alarm);
    const caught = alarmed.filter(r => r.distressed_within_h).length;
    el.querySelector("#split").innerHTML = splitPill(s, w.year);
    el.querySelector("#kpis").innerHTML = `
      <div class="panel kpi"><div class="label">Doanh nghiệp</div><div class="value">${fmt.int(w.n_firms)}</div><div class="foot">${st.industry ? esc(st.industry) : "toàn thị trường"} · ${w.year}</div></div>
      <div class="panel kpi"><div class="label"><span class="dot" style="background:var(--risk)"></span>Bị cảnh báo</div><div class="value">${fmt.int(w.n_alarms)}<small>${fmt.pct(w.n_alarms / Math.max(1, w.n_firms))}</small></div><div class="foot">ngưỡng ${fmt.pct(w.threshold)}</div></div>
      <div class="panel kpi"><div class="label"><span class="dot" style="background:var(--ok)"></span>Cảnh báo đúng</div><div class="value">${fmt.int(caught)}<small>/ ${fmt.int(w.n_alarms)}</small></div><div class="foot">phá sản thật trong ${s.config.horizon} năm sau</div></div>
      <div class="panel kpi"><div class="label">Độ chính xác của cảnh báo</div><div class="value">${w.n_alarms ? fmt.pct(caught / w.n_alarms, 1) : "–"}</div><div class="foot">tỉ lệ nền ${fmt.pct(w.items.filter(r => r.distressed_within_h).length / Math.max(1, w.n_firms))}</div></div>`;
    el.querySelector("#wl-title").textContent = st.onlyAlarms ? `${fmt.int(items.length)} doanh nghiệp bị cảnh báo` : `Top ${items.length} rủi ro cao nhất`;
    const cols = [
      { label: "#", w: "48px", html: r => `<span class="faint tnum">${items.indexOf(r) + 1}</span>` },
      { label: "Doanh nghiệp", html: r => `<div class="firm-id">${esc(r.firm_id)}</div><div class="faint small">${esc(r.industry)}</div>` },
      { label: "Rủi ro", num: true, w: "220px", html: r => riskBar(r.risk, w.threshold, r.alarm) },
      { label: "Trạng thái", html: r => statusPill(r.alarm) },
      { label: "Tín hiệu khớp", num: true, html: r => r.n_patterns ? `<b>${r.n_patterns}</b>` : `<span class="faint">0</span>` },
      { label: "Kết cục thực tế", html: r => r.distressed_within_h
        ? `<span class="pill risk">Phá sản sau ${r.years_to_distress} năm</span>` : `<span class="faint small">Không phá sản trong ${s.config.horizon} năm</span>` },
    ];
    el.querySelector("#wl").innerHTML = table(cols, items, { click: true, empty: "Không có doanh nghiệp nào bị cảnh báo" });
    bindRows(el.querySelector("#wl"), items, r => location.hash = `#/firm/${encodeURIComponent(r.firm_id)}`);
  };

  el.querySelector("#year").onchange = e => { st.year = +e.target.value; load(); };
  el.querySelector("#ind").onchange = e => { st.industry = e.target.value; load(); };
  el.querySelectorAll("#mode button").forEach(b => b.onclick = () => {
    st.onlyAlarms = b.dataset.v === "1";
    el.querySelectorAll("#mode button").forEach(x => x.classList.toggle("on", x === b));
    load();
  });
  await load();
}
