import { api, cached, chainHTML, esc, eventShort, fmt, ICON, patternStory, RATIO_BAD, RATIO_LABEL, setHeader,
  statusPill, stratumLabel, supportCompare, typePill } from "../lib.js";
import { eventStrip, gauge, riskArea, sparkline } from "../charts.js";
import { splitPill } from "./overview.js";

export function signalsHTML(pats, { limit = 6 } = {}) {
  if (!pats.length) return `<div class="empty">Không khớp chuỗi tín hiệu cảnh báo nào.</div>`;
  return pats.slice(0, limit).map(p => `<div class="signal">
    <div><div>${chainHTML(p.pattern)}</div>
      <div class="muted small" style="margin-top:8px">${esc(patternStory(p.pattern))}</div>
      <div class="meta"><span>Tăng rủi ro <b class="gr" style="color:var(--text)">×${fmt.num(p.gr ?? p.growth_rate, 1)}</b></span>
        <span>${esc(stratumLabel(p.stratum))}</span>${typePill(p.type)}</div></div>
    ${supportCompare(p.supp_pos ?? p.support_distressed, p.supp_neg ?? p.support_healthy)}</div>`).join("")
    + (pats.length > limit ? `<div class="faint small" style="padding-top:12px">và ${pats.length - limit} chuỗi khác</div>` : "");
}

export default async function firm(el, [id]) {
  const [s, f] = await Promise.all([cached("/api/summary"), api(`/api/firms/${encodeURIComponent(id)}`)]);
  const model = s.deployed, thr = f.thresholds[model];
  setHeader(`Doanh nghiệp ${f.firm_id}`, `${f.industry} · ${f.years[0].year}–${f.years.at(-1).year}`);
  const ws = f.windows.filter(w => w.risk[model] != null);
  const latest = ws.at(-1);
  const firstAlarm = ws.find(w => w.risk[model] >= thr);
  const years = f.years.map(y => y.year);
  const withData = f.years.filter(y => Object.values(y.ratios).some(v => v != null)).map(y => y.year);
  const lastYears = withData.slice(-6);
  const withSignals = [...ws].reverse().filter(w => w.patterns.length);
  const pick = (withSignals.find(w => w.risk[model] >= thr) || withSignals[0])?.t;
  // highlight the events of the signals matched in that window; list those events first
  const pickWin = withSignals.find(w => w.t === pick);
  const patItems = new Set((pickWin?.patterns || []).flatMap(p => p.pattern.match(/[A-Z]+_[a-z]+/g) || []));
  const allEvents = [...new Set(f.years.flatMap(y => y.events))];
  const order = e => (patItems.has(e) ? 0 : 1) * 1000 + f.years.findIndex(y => y.events.includes(e));
  allEvents.sort((a, b) => order(a) - order(b));

  const lead = f.distress_year && firstAlarm ? f.distress_year - firstAlarm.t : null;
  const testFrom = s.config.valid_end + 1;

  el.innerHTML = `<div class="stack">
  <a class="back" href="#/monitor">${ICON.arrow} Danh sách cảnh báo</a>
  <section class="hero" style="padding:26px 30px">
    <div class="grid" style="grid-template-columns:minmax(0,1fr) auto;align-items:center">
      <div>
        <div class="row wrap" style="gap:10px"><span class="eyebrow">${esc(f.industry)}</span>${latest ? statusPill(latest.risk[model] >= thr) : ""}${latest ? splitPill(s, latest.t) : ""}</div>
        <div class="hero-title" style="font-size:44px;font-family:var(--mono);letter-spacing:-1px">${esc(f.firm_id)}</div>
        <div class="grid g-3" style="max-width:640px;gap:28px;margin-top:14px">
          <div class="kpi"><div class="label">Năm phá sản</div><div class="value" style="font-size:26px">${f.distress_year ?? "–"}</div><div class="foot">${f.distress_year ? "năm nộp đơn" : "chưa ghi nhận"}</div></div>
          <div class="kpi"><div class="label">Cảnh báo đầu tiên</div><div class="value" style="font-size:26px">${firstAlarm ? firstAlarm.t : "–"}</div><div class="foot">${lead != null ? `trước ${lead} năm` : firstAlarm ? "năm quan sát" : "chưa vượt ngưỡng"}</div></div>
          <div class="kpi"><div class="label">Lịch sử dữ liệu</div><div class="value" style="font-size:26px">${years.length}<small>năm</small></div><div class="foot">${years[0]}–${years.at(-1)}</div></div>
        </div>
      </div>
      ${latest ? `<div style="text-align:center">${gauge({ value: latest.risk[model], threshold: thr, label: fmt.pct(latest.risk[model]), alarm: latest.risk[model] >= thr })}
        <div class="faint small">năm quan sát ${latest.t} · ngưỡng ${fmt.pct(thr)}</div></div>` : ""}
    </div>
  </section>

  <div class="panel">
    <div class="panel-head"><div><h2>Đường rủi ro</h2><p class="hint">Xác suất nộp đơn phá sản trong ${s.config.horizon} năm, tính tại mỗi năm quan sát từ 3 năm báo cáo gần nhất.</p></div></div>
    ${ws.length ? riskArea({ xs: ws.map(w => w.t), ys: ws.map(w => w.risk[model]), threshold: thr, fmt: v => fmt.pct(v, 0), fmtThr: v => fmt.pct(v, 1),
      marker: f.distress_year ? { x: f.distress_year, label: `Phá sản ${f.distress_year}` } : null,
      band: ws.some(w => w.t >= testFrom) ? { from: Math.max(testFrom, ws[0].t), to: ws.at(-1).t, label: "ngoài mẫu" } : null }) : `<div class="empty">Chưa đủ lịch sử để chấm điểm</div>`}
  </div>

  <div class="grid g-main">
    <div class="panel">
      <div class="panel-head"><div><h2>Tín hiệu liên quan</h2><p class="hint">Chuỗi tín hiệu (ESP) khai phá từ dữ liệu lịch sử mà doanh nghiệp này khớp, kèm tần suất ở DN sắp phá sản và DN bình thường. Mô hình chấm điểm không dùng các chuỗi này làm đầu vào.</p></div>
        ${withSignals.length ? `<select id="win" style="min-width:200px">${withSignals.map(w => `<option value="${w.t}" ${w.t === pick ? "selected" : ""}>Năm ${w.t} · ${fmt.pct(w.risk[model])}</option>`).join("")}</select>` : ""}</div>
      <div id="signals"></div>
    </div>
    <div class="panel">
      <div class="panel-head"><div><h2>Tỷ số tài chính</h2><p class="hint">${lastYears[0]}–${lastYears.at(-1)}. Đỏ: đang xấu đi.</p></div></div>
      ${Object.keys(f.years[0].ratios).map(k => {
        const v = lastYears.map(y => f.years.find(x => x.year === y).ratios[k]);
        const ok = v.filter(x => x != null), lastVal = ok.at(-1);
        const worse = ok.length > 1 && (ok.at(-1) - ok[0]) * (RATIO_BAD[k] || 0) > 0;
        return `<div class="row between" style="padding:7px 0;border-bottom:1px solid var(--line)">
          <span class="small" style="flex:1">${esc(RATIO_LABEL[k] || k)}</span>
          ${sparkline(v, { color: worse ? "var(--risk)" : "var(--text-3)", width: 96, height: 26 })}
          <b class="tnum small" style="width:70px;text-align:right">${fmt.num(lastVal, 2)}</b></div>`;
      }).join("")}
    </div>
  </div>

  <div class="panel">
    <div class="panel-head"><div><h2>Dòng sự kiện so với ngành</h2><p class="hint">Mỗi ô là một năm tỷ số nằm trong nhóm 20% thấp/cao nhất ngành hoặc biến động mạnh nhất ngành. Tô màu: sự kiện thuộc chuỗi tín hiệu đã khớp ở năm cảnh báo gần nhất.</p></div></div>
    ${allEvents.length ? eventStrip({ years, events: allEvents.slice(0, 16), label: eventShort,
      has: (y, e) => f.years.find(r => r.year === y)?.events.includes(e), highlight: patItems }) : `<div class="empty">Không có sự kiện cực trị</div>`}
  </div></div>`;

  const show = t => {
    const w = withSignals.find(x => x.t === +t);
    el.querySelector("#signals").innerHTML = w ? signalsHTML(w.patterns) : `<div class="empty">Doanh nghiệp chưa khớp chuỗi tín hiệu cảnh báo nào của ngành ${esc(f.industry)}.</div>`;
  };
  show(pick);
  el.querySelector("#win")?.addEventListener("change", e => show(e.target.value));
}
