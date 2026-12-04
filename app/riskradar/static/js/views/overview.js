import { api, cached, esc, fmt, riskBar, setHeader } from "../lib.js";
import { histogram, stackedBars } from "../charts.js";

const st = { year: null };

export const splitOf = (s, y) => y <= s.config.train_end ? "train" : y <= s.config.valid_end ? "valid" : "test";
export const splitPill = (s, y) => ({
  train: `<span class="pill" data-tip="Năm thuộc giai đoạn huấn luyện\nĐiểm rủi ro là trong mẫu (in-sample)">Giai đoạn huấn luyện</span>`,
  valid: `<span class="pill warn" data-tip="Năm dùng để chọn ngưỡng cảnh báo">Giai đoạn kiểm định</span>`,
  test: `<span class="pill accent" data-tip="Mô hình chưa từng thấy các năm này khi huấn luyện">Ngoài mẫu · test</span>`,
}[splitOf(s, y)]);

export default async function overview(el) {
  const s = await cached("/api/summary");
  st.year ??= s.years.at(-1);
  const d = await api(`/api/dashboard?year=${st.year}`);
  setHeader("Tổng quan", `Danh mục ${fmt.int(d.n_firms)} doanh nghiệp niêm yết · năm quan sát ${d.year}`);
  const rate = d.n_alarms / Math.max(1, d.n_firms);
  const recall = d.n_distressed ? d.n_caught / d.n_distressed : null;
  const prec = d.n_alarms ? d.n_caught / d.n_alarms : null;
  const maxRate = Math.max(...d.by_industry.map(r => r.alarms / r.firms));

  el.innerHTML = `<div class="stack">
  <section class="hero">
    <div class="row between wrap" style="align-items:flex-start">
      <div>
        <div class="row" style="gap:10px"><span class="eyebrow">Năm quan sát ${d.year} · dự báo phá sản trong ${s.config.horizon} năm tới</span>${splitPill(s, d.year)}</div>
        <div class="hero-title"><em>${fmt.int(d.n_alarms)} doanh nghiệp</em> cần chú ý</div>
        <div class="hero-sub">Mô hình gắn cờ ${fmt.pct(rate)} danh mục. Trong ${fmt.int(d.n_distressed)} doanh nghiệp thực sự nộp đơn phá sản trong ${s.config.horizon} năm sau đó,
          <b style="color:var(--text)">${fmt.int(d.n_caught)}</b> đã nằm trong danh sách cảnh báo.</div>
      </div>
      <a class="btn primary" href="#/monitor">Mở danh sách cảnh báo
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><path d="M5 12h14M13 6l6 6-6 6"/></svg></a>
    </div>
    <div style="margin-top:24px"><div class="seg" id="years">${s.years.map(y =>
      `<button data-y="${y}" class="${y === d.year ? "on" : ""} ${splitOf(s, y) === "test" ? "test" : ""}">${y}</button>`).join("")}</div></div>
  </section>

  <div class="grid g-4">
    <div class="panel kpi"><div class="label"><span class="dot" style="background:var(--text-3)"></span>Doanh nghiệp quan sát</div>
      <div class="value">${fmt.int(d.n_firms)}</div><div class="foot">có đủ 3 năm báo cáo gần nhất</div></div>
    <div class="panel kpi"><div class="label"><span class="dot" style="background:var(--risk)"></span>Bị cảnh báo</div>
      <div class="value">${fmt.int(d.n_alarms)}<small>${fmt.pct(rate)}</small></div>
      <div class="meter risk"><i style="width:${Math.min(100, rate * 100 * 4)}%"></i></div></div>
    <div class="panel kpi"><div class="label"><span class="dot" style="background:var(--warn)"></span>Phá sản thực tế trong ${s.config.horizon} năm</div>
      <div class="value">${fmt.int(d.n_distressed)}<small>${fmt.pct(d.n_distressed / Math.max(1, d.n_firms))}</small></div>
      <div class="foot">kết cục đã biết, dùng để kiểm tra cảnh báo</div></div>
    <div class="panel kpi"><div class="label"><span class="dot" style="background:var(--ok)"></span>Bắt được trước khi phá sản</div>
      <div class="value">${recall == null ? "–" : fmt.pct(recall, 0)}<small>${fmt.int(d.n_caught)}/${fmt.int(d.n_distressed)}</small></div>
      <div class="meter ok"><i style="width:${(recall ?? 0) * 100}%"></i></div></div>
  </div>

  <div class="grid g-main">
    <div class="panel">
      <div class="panel-head"><div><h2>Cảnh báo qua các năm</h2><p class="hint">Mỗi cột là số DN bị cảnh báo. Phần đỏ: thực sự phá sản trong ${s.config.horizon} năm sau. Bấm một cột để xem năm đó.</p></div>
        <div class="legend"><span><i style="background:var(--risk)"></i>Cảnh báo đúng</span><span><i style="background:var(--bar-neutral)"></i>Chưa xảy ra</span></div></div>
      <div id="trend">${stackedBars({ cats: d.trend.map(t => t.year), highlight: d.year, width: 700, height: 250, fmt: v => fmt.int(v), series: [
        { name: "Cảnh báo đúng", color: "var(--risk)", values: d.trend.map(t => t.caught) },
        { name: "Chưa xảy ra", color: "var(--bar-neutral)", values: d.trend.map(t => t.alarms - t.caught) }] })}</div>
    </div>
    <div class="panel">
      <div class="panel-head"><div><h2>Phân bố điểm rủi ro</h2><p class="hint">Ngưỡng cảnh báo ${fmt.pct(d.threshold)}: báo động giả 10% trên giai đoạn kiểm định.</p></div></div>
      ${histogram({ bins: d.risk_hist, threshold: d.threshold, width: 440, height: 250, fmtEdge: v => v >= 1 ? "100%" : fmt.pct(v, v < .01 ? 1 : 0) })}
      <div class="row small faint" style="gap:16px;margin-top:6px"><span><b style="color:var(--risk)">■</b> trên ngưỡng</span><span><b style="color:var(--warn)">■</b> chứa ngưỡng</span></div>
    </div>
  </div>

  <div class="grid g-side">
    <div class="panel">
      <div class="panel-head"><div><h2>Rủi ro cao nhất năm ${d.year}</h2><p class="hint">Bấm để xem hồ sơ và tín hiệu giải thích.</p></div></div>
      ${d.top.map((r, i) => `<a class="list-firm" href="#/firm/${encodeURIComponent(r.firm_id)}">
        <span class="rank">${i + 1}</span>
        <div style="min-width:0"><div class="firm-id">${esc(r.firm_id)}</div><div class="faint small">${esc(r.industry)}${r.distressed_within_h ? ` · <span style="color:var(--risk)">đã phá sản sau đó</span>` : ""}</div></div>
        ${riskBar(r.risk, d.threshold, r.alarm)}</a>`).join("")}
    </div>
    <div class="panel flush">
      <div class="panel-head"><div><h2>Theo ngành</h2><p class="hint">Tỉ lệ bị cảnh báo và số ca phá sản bắt được trong từng ngành.</p></div></div>
      <div class="table-wrap"><table class="t"><thead><tr><th>Ngành</th><th class="num">DN</th><th style="width:34%">Tỉ lệ cảnh báo</th><th class="num">Bắt được</th></tr></thead><tbody>
      ${d.by_industry.map(r => `<tr class="click" data-ind="${esc(r.industry)}"><td>${esc(r.industry)}</td><td class="num faint">${fmt.int(r.firms)}</td>
        <td><div class="row" style="gap:10px"><div class="meter risk" style="flex:1"><i style="width:${(r.alarms / r.firms) / (maxRate || 1) * 100}%"></i></div>
          <span class="tnum small" style="width:86px;text-align:right">${fmt.int(r.alarms)} · ${fmt.pct(r.alarms / r.firms, 0)}</span></div></td>
        <td class="num">${r.distressed ? `<b>${fmt.int(r.caught)}</b><span class="faint">/${fmt.int(r.distressed)}</span>` : `<span class="faint">–</span>`}</td></tr>`).join("")}
      </tbody></table></div>
    </div>
  </div></div>`;

  el.querySelectorAll("#years button").forEach(b => b.onclick = () => { st.year = +b.dataset.y; overview(el); });
  el.querySelectorAll("#trend [data-cat]").forEach(g => g.onclick = () => { st.year = +g.dataset.cat; overview(el); });
  el.querySelectorAll("tr[data-ind]").forEach(tr => tr.onclick = () => {
    sessionStorage.setItem("monitor", JSON.stringify({ year: d.year, industry: tr.dataset.ind }));
    location.hash = "#/monitor";
  });
}
