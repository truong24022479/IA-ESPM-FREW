// Shared helpers: API access, escaping, formatting, event/pattern rendering, tooltip, tables.

export async function api(path, opts = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!r.ok) {
    let msg = r.statusText;
    try { const j = await r.json(); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch {}
    throw new Error(msg);
  }
  return r.json();
}

const cache = new Map();
export function cached(path) {
  if (!cache.has(path)) cache.set(path, api(path).catch(e => { cache.delete(path); throw e; }));
  return cache.get(path);
}

const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
export const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ESC[c]);

// Vietnamese number style: 0,181 · 10.941 · 2,1%
const nf = (d) => new Intl.NumberFormat("vi-VN", { minimumFractionDigits: d, maximumFractionDigits: d });
export const fmt = {
  pct: (v, d = 1) => v == null ? "–" : `${nf(d).format(v * 100)}%`,
  num: (v, d = 3) => v == null ? "–" : nf(d).format(v),
  int: v => v == null ? "–" : nf(0).format(v),
  sci: v => v == null ? "–" : (v < 1e-3 ? Number(v).toExponential(1).replace(".", ",") : nf(3).format(v)),
  signed: (v, d = 3) => v == null ? "–" : `${v >= 0 ? "+" : "−"}${nf(d).format(Math.abs(v))}`,
};

export const RATIO_LABEL = {
  roa: "ROA", net_margin: "Biên lợi nhuận ròng", current_ratio: "Thanh toán hiện hành", leverage: "Đòn bẩy (nợ / tài sản)",
  asset_turnover: "Vòng quay tài sản", sales_growth: "Tăng trưởng doanh thu", receivable_days: "Số ngày phải thu",
  inventory_days: "Số ngày tồn kho", retained_to_assets: "LN giữ lại / tài sản", working_capital: "Vốn lưu động / tài sản",
  market_to_liab: "Vốn hóa / tổng nợ", ebitda_to_liab: "EBITDA / tổng nợ", interest_cov: "Khả năng trả lãi", ocf_to_debt: "OCF / tổng nợ",
};
// direction in which a ratio is "worse" (used for colouring sparklines): -1 lower is worse, +1 higher is worse
export const RATIO_BAD = {
  roa: -1, net_margin: -1, current_ratio: -1, leverage: 1, asset_turnover: -1, sales_growth: -1, receivable_days: 1,
  inventory_days: 1, retained_to_assets: -1, working_capital: -1, market_to_liab: -1, ebitda_to_liab: -1,
};
export const CODE_LABEL = {
  ROA: "ROA", NPM: "biên lợi nhuận", CR: "khả năng thanh toán", LEV: "đòn bẩy", ATO: "vòng quay tài sản",
  SG: "tăng trưởng doanh thu", DSO: "ngày phải thu", DIO: "ngày tồn kho", RE: "LN giữ lại / tài sản",
  WC: "vốn lưu động", MVL: "vốn hóa / nợ", EBD: "EBITDA / nợ", ICR: "khả năng trả lãi", OCF: "OCF / nợ",
};
const SUFFIX = { lo: "thấp (nhóm 20% thấp nhất ngành)", hi: "cao (nhóm 20% cao nhất ngành)", dn: "giảm mạnh so với ngành", up: "tăng mạnh so với ngành" };
const VERB = { lo: "thấp", hi: "cao", dn: "giảm mạnh", up: "tăng mạnh" };
export const eventTitle = e => { const [c, s] = e.split("_"); return `${CODE_LABEL[c] || c} ${SUFFIX[s] || s}`; };
export const eventShort = e => { const [c, s] = e.split("_"); return `${CODE_LABEL[c] || c} ${VERB[s] || s}`; };
export const eventChip = e => `<span class="ev ${esc(e.split("_")[1])}" data-tip="${esc(eventTitle(e))}">${esc(e)}</span>`;

export const parsePattern = p => String(p).split(" -> ").map(el => el.replace(/[{}]/g, "").split(", "));
export const chainHTML = p => `<span class="chain">${parsePattern(p).map(step =>
  `<span class="step">${step.map(eventChip).join("")}</span>`).join('<span class="to">→</span>')}</span>`;
// plain-language reading of a pattern
export const patternStory = p => parsePattern(p).map((step, i) =>
  `${i ? "rồi " : ""}${step.map(eventShort).join(" và ")}`).join(", ");

export const typeLabel = t => ({ "industry-specific": "riêng ngành", shared: "nhiều ngành", universal: "mọi ngành", "pooled-only": "toàn thị trường" }[t] || t);
export const typePill = t => `<span class="pill ${t === "universal" ? "ok" : t === "industry-specific" ? "warn" : "accent"}">${esc(typeLabel(t))}</span>`;
export const statusPill = on => on ? `<span class="pill risk live"><span class="dot"></span>Cảnh báo</span>` : `<span class="pill ok"><span class="dot"></span>Bình thường</span>`;
export const stratumLabel = s => s === "ALL" ? "Toàn thị trường" : s;

export function riskBar(risk, thr, alarm) {
  const scale = v => Math.min(100, Math.sqrt(Math.max(0, v)) * 100);  // sqrt scale: small risks stay visible
  return `<div class="riskbar"><div class="track"><div class="fill ${alarm ? "hot" : ""}" style="width:${scale(risk)}%"></div>
    <div class="thr" style="left:${scale(thr)}%" data-tip="Ngưỡng cảnh báo ${fmt.pct(thr)}"></div></div><b>${fmt.pct(risk)}</b></div>`;
}

export function supportCompare(pos, neg) {
  const m = Math.max(pos, neg, 1e-9);
  return `<div class="cmp">
    <div class="r"><span>Sắp phá sản</span><div class="bar"><i class="pos" style="width:${pos / m * 100}%"></i></div><span class="v">${fmt.pct(pos, 0)}</span></div>
    <div class="r"><span>Bình thường</span><div class="bar"><i class="neg" style="width:${neg / m * 100}%"></i></div><span class="v">${fmt.pct(neg, 0)}</span></div></div>`;
}

// ---- tooltip: any element with data-tip shows it on hover (plain text, first line bold)
const tip = () => document.getElementById("tooltip");
document.addEventListener("mousemove", e => {
  const el = e.target.closest?.("[data-tip]");
  const t = tip();
  if (!el) { t.style.opacity = 0; return; }
  t.replaceChildren(...el.getAttribute("data-tip").split("\n").map((line, i) => {
    const d = document.createElement("div");
    d.textContent = line;
    if (i === 0) d.style.fontWeight = 600; else d.style.color = "var(--text-2)";
    return d;
  }));
  const x = Math.min(e.clientX + 16, innerWidth - t.offsetWidth - 8);
  const y = Math.min(e.clientY + 16, innerHeight - t.offsetHeight - 8);
  t.style.left = `${x}px`; t.style.top = `${y}px`; t.style.opacity = 1;
});

export function setHeader(title, sub = "") {
  document.getElementById("page-title").textContent = title;
  document.getElementById("page-sub").textContent = sub;
  document.title = `${title} · Risk Radar`;
}

export function table(cols, rows, { click = false, empty = "Không có dữ liệu" } = {}) {
  if (!rows.length) return `<div class="empty">${esc(empty)}</div>`;
  const head = cols.map(c => `<th class="${c.num ? "num" : ""}" style="${c.w ? `width:${c.w}` : ""}">${esc(c.label)}</th>`).join("");
  const body = rows.map((r, i) => `<tr ${click ? `class="click" data-row="${i}"` : ""}>${
    cols.map(c => `<td class="${c.num ? "num" : ""}">${c.html ? c.html(r) : esc(c.get ? c.get(r) : r[c.key])}</td>`).join("")}</tr>`).join("");
  return `<div class="table-wrap"><table class="t"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

export function bindRows(root, rows, onRow) {
  root.querySelectorAll("tr[data-row]").forEach(tr => tr.addEventListener("click", () => onRow(rows[+tr.dataset.row])));
}

export const ICON = {
  info: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/></svg>`,
  warn: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 3l9 16H3z"/><path d="M12 10v4M12 17h.01"/></svg>`,
  arrow: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M15 18l-6-6 6-6"/></svg>`,
};
