// Hand-rolled SVG charts: gradient areas, rounded bars, a radial risk gauge, sparklines.
// Colours are CSS variables (style attributes) so both themes work; hover text via data-tip.
import { esc } from "./lib.js";

let uid = 0;
const id = p => `${p}${++uid}`;

function niceStep(raw) {
  const p = 10 ** Math.floor(Math.log10(raw)), f = raw / p;
  return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
}
function ticks(lo, hi, n = 4) {
  const step = niceStep((hi - lo) / n || 1), out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
const smooth = pts => pts.map((p, i) => {
  if (!i) return `M${p[0]},${p[1]}`;
  const q = pts[i - 1], cx = (q[0] + p[0]) / 2;
  return `C${cx},${q[1]} ${cx},${p[1]} ${p[0]},${p[1]}`;
}).join("");

/** Risk over time: gradient area + line, threshold rule, optional event marker and shaded band. */
export function riskArea({ xs, ys, threshold, marker, band, fmt, fmtThr = fmt, width = 1000, height = 300, yMax }) {
  const W = width, H = height, L = 52, R = 24, T = 26, B = 34;
  const top = yMax ?? Math.max(threshold * 1.6, ...ys.filter(v => v != null)) * 1.12;
  const xmin = Math.min(...xs), xmax = Math.max(...xs, marker?.x ?? -Infinity, xmin + 1);
  const X = v => L + (v - xmin) / (xmax - xmin) * (W - L - R);
  const Y = v => T + (1 - v / top) * (H - T - B);
  const pts = xs.map((x, i) => ys[i] == null ? null : [X(x), Y(ys[i]), x, ys[i]]).filter(Boolean);
  const g = id("ga"), gl = id("gl");
  const line = smooth(pts);
  const area = pts.length ? `${line}L${pts.at(-1)[0]},${Y(0)}L${pts[0][0]},${Y(0)}Z` : "";
  const yt = ticks(0, top, 4);
  return `<div class="chart"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="risk over time">
    <defs>
      <linearGradient id="${g}" x1="0" x2="0" y1="0" y2="1"><stop offset="0" style="stop-color:var(--risk);stop-opacity:.35"/><stop offset="1" style="stop-color:var(--risk);stop-opacity:0"/></linearGradient>
      <linearGradient id="${gl}" x1="0" x2="1"><stop offset="0" style="stop-color:var(--accent)"/><stop offset="1" style="stop-color:var(--risk)"/></linearGradient>
    </defs>
    ${band ? `<rect x="${X(band.from) - 10}" y="${T - 14}" width="${X(band.to) - X(band.from) + 20}" height="${H - T - B + 14}" rx="10" style="fill:var(--accent-soft);opacity:.6"/>
      <text x="${X(band.from) - 2}" y="${T - 2}" style="fill:var(--accent);font-weight:600;font-size:11px">${esc(band.label)}</text>` : ""}
    ${yt.map(v => `<line class="gridl" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 10}" y="${Y(v) + 4}" text-anchor="end">${fmt(v)}</text>`).join("")}
    ${xs.map(x => `<text x="${X(x)}" y="${H - 10}" text-anchor="middle">${x}</text>`).join("")}
    <path d="${area}" style="fill:url(#${g})"/>
    <path class="draw" d="${line}" fill="none" style="stroke:url(#${gl})" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="${L}" x2="${W - R}" y1="${Y(threshold)}" y2="${Y(threshold)}" style="stroke:var(--risk)" stroke-dasharray="4 5" stroke-width="1.5" opacity=".8"/>
    <text x="${W - R}" y="${Y(threshold) - 8}" text-anchor="end" style="fill:var(--risk);font-weight:600">ngưỡng cảnh báo ${fmtThr(threshold)}</text>
    ${marker ? `<line x1="${X(marker.x)}" x2="${X(marker.x)}" y1="${T - 6}" y2="${H - B}" style="stroke:var(--text-2)" stroke-dasharray="2 4"/>
      <rect x="${X(marker.x) - 46}" y="${T - 24}" width="92" height="22" rx="11" style="fill:var(--risk)"/>
      <text x="${X(marker.x)}" y="${T - 9}" text-anchor="middle" style="fill:#fff;font-weight:700">${esc(marker.label)}</text>` : ""}
    ${pts.map(p => `<g data-tip="${esc(`Năm ${p[2]}\nRủi ro ${fmt(p[3])}${p[3] >= threshold ? " · vượt ngưỡng" : ""}`)}">
      <rect class="hit" x="${p[0] - 16}" y="${T}" width="32" height="${H - T - B}"/>
      <circle cx="${p[0]}" cy="${p[1]}" r="${p[3] >= threshold ? 5.5 : 4}" style="fill:${p[3] >= threshold ? "var(--risk)" : "var(--panel)"};stroke:${p[3] >= threshold ? "var(--panel)" : "var(--accent)"}" stroke-width="2"/></g>`).join("")}
  </svg></div>`;
}

/** Vertical stacked bars (one stack per category). */
export function stackedBars({ cats, series, fmt = v => v, width = 900, height = 260, highlight }) {
  const W = width, H = height, L = 44, R = 8, T = 14, B = 30;
  const tot = cats.map((_, i) => series.reduce((a, s) => a + (s.values[i] || 0), 0));
  const top = Math.max(...tot) * 1.1 || 1;
  const Y = v => T + (1 - v / top) * (H - T - B);
  const band = (W - L - R) / cats.length, bw = Math.min(30, band * .62);
  return `<div class="chart"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="stacked bars">
    ${ticks(0, top, 4).map(v => `<line class="gridl" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${fmt(v)}</text>`).join("")}
    ${cats.map((c, i) => {
      const x = L + i * band + (band - bw) / 2;
      let acc = 0;
      const segs = series.map((s, j) => {
        const v = s.values[i] || 0, y1 = Y(acc), y2 = Y(acc + v); acc += v;
        const last = j === series.length - 1 || series.slice(j + 1).every(t => !(t.values[i] > 0));
        const h = Math.max(0, y1 - y2 - (j ? 2 : 0));
        return v > 0 ? `<rect class="rise" style="fill:${s.color};animation-delay:${i * 25}ms" x="${x}" y="${y2}" width="${bw}" height="${h}" rx="${last ? 5 : 1.5}"/>` : "";
      }).join("");
      const tip = `${c}\n${series.map(s => `${s.name}: ${fmt(s.values[i] || 0)}`).join("\n")}`;
      const on = highlight === c;
      return `<g data-tip="${esc(tip)}" style="cursor:pointer" data-cat="${esc(c)}">
        <rect class="hit" x="${L + i * band}" y="${T}" width="${band}" height="${H - T - B}"/>
        ${on ? `<rect x="${L + i * band + 2}" y="${T - 6}" width="${band - 4}" height="${H - T - B + 6}" rx="8" style="fill:var(--accent-soft)"/>` : ""}
        ${segs}
        <text x="${x + bw / 2}" y="${H - 9}" text-anchor="middle" class="${on ? "ink" : ""}" style="${on ? "font-weight:700" : ""}">${i % 2 && cats.length > 12 && !on ? "" : esc(c)}</text></g>`;
    }).join("")}
  </svg></div>`;
}

/** Histogram with labelled bins and a threshold marker between bins. */
export function histogram({ bins, threshold, width = 520, height = 230, fmtEdge }) {
  const W = width, H = height, L = 8, R = 8, T = 24, B = 40;
  const top = Math.max(...bins.map(b => b.n)) * 1.15 || 1;
  const band = (W - L - R) / bins.length, bw = band - 8;
  const Y = v => T + (1 - v / top) * (H - T - B);
  return `<div class="chart"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="risk distribution">
    ${bins.map((b, i) => {
      const x = L + i * band + 4;
      // a bin is "alarm" when it lies above the threshold; the bin that contains it is amber
      const fill = b.lo >= threshold ? "var(--risk)" : b.hi > threshold ? "var(--warn)" : "var(--bar-neutral)";
      return `<g data-tip="${esc(`Rủi ro ${fmtEdge(b.lo)}–${fmtEdge(b.hi)}\n${b.n} doanh nghiệp`)}">
        <rect class="rise" x="${x}" y="${Y(b.n)}" width="${bw}" height="${Y(0) - Y(b.n)}" rx="6" style="fill:${fill};animation-delay:${i * 40}ms"/>
        <text x="${x + bw / 2}" y="${Y(b.n) - 7}" text-anchor="middle" class="ink2" style="font-weight:600">${b.n}</text>
        <text x="${x + bw / 2}" y="${H - 22}" text-anchor="middle">${fmtEdge(b.lo)}</text></g>`;
    }).join("")}
    <text x="${W / 2}" y="${H - 4}" text-anchor="middle" style="font-size:11px">xác suất phá sản trong 2 năm (cận dưới mỗi nhóm)</text>
  </svg></div>`;
}

/** Radial gauge, 240° sweep on a sqrt scale so small probabilities stay readable. */
export function gauge({ value, threshold, size = 220, label = "", alarm }) {
  const S = size, c = S / 2, r = S / 2 - 16, a0 = -210, sweep = 240;
  const f = v => Math.sqrt(Math.max(0, Math.min(1, v)));
  const pt = deg => [c + r * Math.cos(deg * Math.PI / 180), c + r * Math.sin(deg * Math.PI / 180)];
  const arc = (from, to) => { const [x1, y1] = pt(from), [x2, y2] = pt(to); return `M${x1},${y1}A${r},${r} 0 ${to - from > 180 ? 1 : 0} 1 ${x2},${y2}`; };
  const end = a0 + sweep * f(value), tdeg = a0 + sweep * f(threshold), g = id("gg");
  const [tx1, ty1] = [c + (r - 13) * Math.cos(tdeg * Math.PI / 180), c + (r - 13) * Math.sin(tdeg * Math.PI / 180)];
  const [tx2, ty2] = [c + (r + 13) * Math.cos(tdeg * Math.PI / 180), c + (r + 13) * Math.sin(tdeg * Math.PI / 180)];
  const len = Math.PI * 2 * r * sweep / 360 * f(value);
  return `<div class="gauge-wrap"><svg width="${S}" height="${S * .86}" viewBox="0 0 ${S} ${S * .86}">
    <defs><linearGradient id="${g}" x1="0" x2="1"><stop offset="0" style="stop-color:${alarm ? "var(--warn)" : "var(--accent)"}"/><stop offset="1" style="stop-color:${alarm ? "var(--risk)" : "var(--accent-2)"}"/></linearGradient></defs>
    <path d="${arc(a0, a0 + sweep)}" fill="none" style="stroke:var(--muted-bar)" stroke-width="14" stroke-linecap="round"/>
    <path class="gauge-arc" d="${arc(a0, Math.max(a0 + .5, end))}" fill="none" style="stroke:url(#${g});stroke-dasharray:${len};stroke-dashoffset:${len};animation:draw 1.2s cubic-bezier(.3,.7,.2,1) forwards" stroke-width="14" stroke-linecap="round"/>
    <line x1="${tx1}" y1="${ty1}" x2="${tx2}" y2="${ty2}" style="stroke:var(--text)" stroke-width="2.5" stroke-linecap="round" data-tip="Ngưỡng cảnh báo"/>
  </svg><div class="center" style="top:${c}px"><div><div class="big" style="color:${alarm ? "var(--risk)" : "var(--text)"}">${esc(label)}</div>
    <div class="faint small" style="margin-top:6px">xác suất phá sản ≤ 2 năm</div></div></div></div>`;
}

/** Tiny sparkline; the last point is marked. */
export function sparkline(vals, { width = 120, height = 32, color = "var(--accent)" } = {}) {
  const v = vals.map(x => (x == null || Number.isNaN(x) ? null : x));
  const ok = v.filter(x => x != null);
  if (ok.length < 2) return `<span class="faint small">–</span>`;
  const lo = Math.min(...ok), hi = Math.max(...ok), span = hi - lo || 1;
  const pts = v.map((x, i) => x == null ? null : [3 + i / (v.length - 1) * (width - 6), 3 + (1 - (x - lo) / span) * (height - 6)]).filter(Boolean);
  const last = pts.at(-1);
  return `<svg width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" style="display:block;overflow:visible">
    <path d="${pts.map((p, i) => `${i ? "L" : "M"}${p[0]},${p[1]}`).join("")}" fill="none" style="stroke:${color}" stroke-width="1.8" stroke-linejoin="round"/>
    <circle cx="${last[0]}" cy="${last[1]}" r="3" style="fill:${color}"/></svg>`;
}

/** Event matrix: rows = events, columns = years, a dot where the event occurred. */
export function eventStrip({ years, events, has, highlight = new Set(), label, width = 1000 }) {
  const W = width, L = 230, R = 12, rowH = 26, T = 6, H = T + events.length * rowH + 26;
  const X = i => L + (i + .5) * (W - L - R) / years.length;
  return `<div class="chart"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="events by year">
    ${events.map((e, j) => {
      const y = T + j * rowH + rowH / 2, bad = /_(lo|dn)$/.test(e), hot = highlight.has(e);
      return `<line class="gridl" x1="${L}" x2="${W - R}" y1="${y}" y2="${y}"/>
        <text x="${L - 12}" y="${y + 4}" text-anchor="end" class="${hot ? "ink" : ""}" style="font-size:12px;${hot ? "font-weight:600" : ""}">${esc(label(e))}</text>
        ${years.map((yr, i) => has(yr, e) ? `<rect x="${X(i) - 9}" y="${y - 9}" width="18" height="18" rx="5"
          style="fill:${hot ? (bad ? "var(--risk)" : "var(--info)") : "var(--muted-bar)"}" data-tip="${esc(`${yr}\n${label(e)}`)}"/>` : "").join("")}`;
    }).join("")}
    ${years.map((yr, i) => `<text x="${X(i)}" y="${H - 6}" text-anchor="middle">${i % 2 && years.length > 14 ? "" : yr}</text>`).join("")}
  </svg></div>`;
}

/** Horizontal bars with optional confidence whiskers (forest plot) and a reference line.
 *  rows: [{label, value, lo, hi, color, tip, bold, sub, dot}] */
export function hbars({ rows, fmt = v => v, width = 760, rowH = 30, labelW = 210, ref, refLabel, min, max, zero = true }) {
  const W = width, L = labelW, R = 70, T = ref != null ? 24 : 6, H = T + rows.length * rowH + 24;
  const vals = rows.flatMap(r => [r.value, r.lo, r.hi]).filter(v => v != null && Number.isFinite(v));
  let lo = min ?? Math.min(zero ? 0 : Infinity, ...vals), hi = max ?? Math.max(...vals, ref ?? -Infinity);
  if (hi === lo) hi = lo + 1;
  const pad = (hi - lo) * .04;
  if (min == null && lo < 0) lo -= pad;
  if (max == null) hi += pad;
  const X = v => L + (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo) * (W - L - R);
  const base = Math.max(lo, Math.min(hi, 0));
  return `<div class="chart"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="bar chart">
    ${ticks(lo, hi, 5).map(v => `<line class="gridl" x1="${X(v)}" x2="${X(v)}" y1="${T - 4}" y2="${H - 22}"/><text x="${X(v)}" y="${H - 6}" text-anchor="middle">${fmt(v)}</text>`).join("")}
    ${lo < 0 ? `<line x1="${X(0)}" x2="${X(0)}" y1="${T - 4}" y2="${H - 22}" style="stroke:var(--text-3)" stroke-width="1"/>` : ""}
    ${rows.map((r, i) => {
      const y = T + i * rowH, cy = y + rowH / 2, bh = Math.min(16, rowH * .56);
      const a = X(Math.min(r.value, base)), b = X(Math.max(r.value, base));
      const ci = r.lo != null && r.hi != null;
      const tip = r.tip ?? `${r.label}\n${fmt(r.value)}${ci ? ` [${fmt(r.lo)}; ${fmt(r.hi)}]` : ""}`;
      const end = Math.max(ci ? X(r.hi) : 0, r.dot ? X(r.value) + 6 : b);
      return `<g data-tip="${esc(tip)}"><rect class="hit" x="0" y="${y}" width="${W}" height="${rowH}"/>
        <text x="${L - 12}" y="${cy + 4}" text-anchor="end" class="${r.bold ? "ink" : "ink2"}" style="font-size:12px;${r.bold ? "font-weight:700" : ""}">${esc(r.label)}</text>
        ${r.dot ? "" : `<rect class="rise" x="${a}" y="${cy - bh / 2}" width="${Math.max(1.5, b - a)}" height="${bh}" rx="4" style="fill:${r.color || "var(--accent)"};animation-delay:${i * 30}ms"/>`}
        ${ci ? `<line x1="${X(r.lo)}" x2="${X(r.hi)}" y1="${cy}" y2="${cy}" style="stroke:var(--text)" stroke-width="1.6"/>
          <line x1="${X(r.lo)}" x2="${X(r.lo)}" y1="${cy - 5}" y2="${cy + 5}" style="stroke:var(--text)" stroke-width="1.6"/>
          <line x1="${X(r.hi)}" x2="${X(r.hi)}" y1="${cy - 5}" y2="${cy + 5}" style="stroke:var(--text)" stroke-width="1.6"/>` : ""}
        ${r.dot ? `<circle cx="${X(r.value)}" cy="${cy}" r="5.5" style="fill:${r.color || "var(--accent)"};stroke:var(--panel)" stroke-width="2"/>` : ""}
        <text x="${end + 8}" y="${cy + 4}" class="ink" style="font-weight:600">${esc(r.sub ?? fmt(r.value))}</text></g>`;
    }).join("")}
    ${ref != null ? `<line x1="${X(ref)}" x2="${X(ref)}" y1="${T - 8}" y2="${H - 22}" style="stroke:var(--warn)" stroke-dasharray="4 4" stroke-width="1.5"/>
      <text x="${X(ref)}" y="${T - 12}" text-anchor="middle" style="fill:var(--warn);font-weight:600">${esc(refLabel ?? fmt(ref))}</text>` : ""}
  </svg></div>`;
}

/** Multi-series line chart on one y-axis. series: [{name, color, values, dash, band:[lo[],hi[]]}]. */
export function lineChart({ xs, series, fmtX = v => v, fmtY = v => v, width = 560, height = 260, xLabel = "", yLabel = "", logY = false, logX = false, yMin, labels = true, labelW = 120 }) {
  const W = width, H = height, L = 56, R = labels ? labelW : 20, T = 22, B = xLabel ? 44 : 30;
  const all = series.flatMap(s => [...s.values, ...(s.band ? [...s.band[0], ...s.band[1]] : [])]).filter(v => v != null && Number.isFinite(v));
  const ty = v => logY ? Math.log10(v) : v, tx = v => logX ? Math.log10(v) : v;
  const ylo = yMin ?? (logY ? 10 ** Math.floor(Math.log10(Math.min(...all))) : Math.min(0, ...all));
  let yhi = Math.max(...all);
  yhi = logY ? 10 ** Math.ceil(Math.log10(yhi)) : yhi * 1.08;
  const xlo = Math.min(...xs.map(tx)), xhi = Math.max(...xs.map(tx));
  const X = v => L + (tx(v) - xlo) / ((xhi - xlo) || 1) * (W - L - R);
  const Y = v => T + (1 - (ty(v) - ty(ylo)) / ((ty(yhi) - ty(ylo)) || 1)) * (H - T - B);
  const yt = logY
    ? Array.from({ length: Math.round(Math.log10(yhi / ylo)) + 1 }, (_, i) => ylo * 10 ** i)
    : ticks(ylo, yhi, 4);
  // end-of-line labels: sort by y, then push apart so no two are closer than 14px
  const endY = series.map((s, i) => {
    const k = s.values.map((v, j) => v == null ? -1 : j).filter(j => j >= 0).at(-1);
    return { i, y: k == null ? 0 : Y(s.values[k]) };
  }).sort((a, b) => a.y - b.y);
  for (let k = 1; k < endY.length; k++) endY[k].y = Math.max(endY[k].y, endY[k - 1].y + 14);
  const over = endY.length ? endY.at(-1).y - (H - B) : 0;
  if (over > 0) for (let k = endY.length - 1; k >= 0; k--) endY[k].y = Math.min(endY[k].y - over, k < endY.length - 1 ? endY[k + 1].y - 14 : Infinity);
  const labY = Object.fromEntries(endY.map(e => [e.i, e.y]));
  return `<div class="chart"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="line chart">
    ${yt.map(v => `<line class="gridl" x1="${L}" x2="${W - R + (labels ? 8 : 0)}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${fmtY(v)}</text>`).join("")}
    ${xs.map(x => `<text x="${X(x)}" y="${H - (xLabel ? 26 : 10)}" text-anchor="middle">${fmtX(x)}</text>`).join("")}
    ${xLabel ? `<text x="${L + (W - L - R) / 2}" y="${H - 6}" text-anchor="middle" style="font-size:11px">${esc(xLabel)}</text>` : ""}
    ${yLabel ? `<text x="${L - 8}" y="${T - 10}" style="font-size:11px">${esc(yLabel)}</text>` : ""}
    ${series.map((s, si) => {
      const pts = xs.map((x, i) => s.values[i] == null ? null : [X(x), Y(s.values[i]), x, s.values[i]]).filter(Boolean);
      const band = s.band ? `<path d="${xs.map((x, i) => `${i ? "L" : "M"}${X(x)},${Y(s.band[1][i])}`).join("")}${[...xs].reverse().map((x, j) => `L${X(x)},${Y(s.band[0][xs.length - 1 - j])}`).join("")}Z" style="fill:${s.color};opacity:.14"/>` : "";
      const ly = labY[si];
      return `${band}<path class="draw" d="${pts.map((p, i) => `${i ? "L" : "M"}${p[0]},${p[1]}`).join("")}" fill="none" style="stroke:${s.color}" stroke-width="2" ${s.dash ? `stroke-dasharray="5 4"` : ""} stroke-linejoin="round"/>
        ${pts.map(p => `<g data-tip="${esc(`${s.name}\n${fmtX(p[2])}: ${fmtY(p[3])}`)}"><circle cx="${p[0]}" cy="${p[1]}" r="10" class="hit"/><circle cx="${p[0]}" cy="${p[1]}" r="4" style="fill:${s.color};stroke:var(--panel)" stroke-width="2"/></g>`).join("")}
        ${labels && pts.length ? `<text x="${pts.at(-1)[0] + 10}" y="${ly + 4}" style="fill:var(--text-2);font-weight:600;font-size:11.5px">${esc(s.name)}</text>` : ""}`;
    }).join("")}
  </svg></div>`;
}

/** Scatter of supports with growth-rate iso-lines (y = GR * x). points: [{x, y, color, tip}] */
export function supportScatter({ points, isos = [1.5, 3, 10], width = 560, height = 400 }) {
  const W = width, H = height, L = 52, R = 16, T = 22, B = 44;
  const xmax = Math.min(1, Math.max(...points.map(p => p.x)) * 1.08), ymax = 1;
  const X = v => L + v / xmax * (W - L - R), Y = v => T + (1 - v / ymax) * (H - T - B);
  const pct = v => `${Math.round(v * 100)}%`;
  return `<div class="chart"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="support scatter">
    ${ticks(0, ymax, 5).map(v => `<line class="gridl" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${pct(v)}</text>`).join("")}
    ${ticks(0, xmax, 5).map(v => `<text x="${X(v)}" y="${H - 26}" text-anchor="middle">${pct(v)}</text>`).join("")}
    <text x="${L + (W - L - R) / 2}" y="${H - 6}" text-anchor="middle" style="font-size:11px">supp⁻: tỉ lệ chuỗi DN bình thường chứa mẫu</text>
    <text x="${L - 8}" y="${T - 10}" style="font-size:11px">supp⁺: tỉ lệ chuỗi DN sắp phá sản chứa mẫu</text>
    ${isos.map(g => { const x2 = Math.min(xmax, ymax / g); return `<line x1="${X(0)}" y1="${Y(0)}" x2="${X(x2)}" y2="${Y(x2 * g)}" style="stroke:var(--text-3)" stroke-dasharray="3 4"/>
      <text x="${X(x2) + 4}" y="${Y(x2 * g) + 12}" style="font-size:11px;fill:var(--text-2)">GR = ${String(g).replace(".", ",")}</text>`; }).join("")}
    ${points.map(p => `<circle cx="${X(p.x)}" cy="${Y(p.y)}" r="3.2" style="fill:${p.color};opacity:.75" data-tip="${esc(p.tip)}"/>`).join("")}
  </svg></div>`;
}

/** Dumbbell rows: two values per row on a shared axis (e.g. P20 and P80 of a ratio per industry). */
export function dumbbell({ rows, fmt = v => v, width = 760, rowH = 28, labelW = 200, colors = ["var(--info)", "var(--risk)"], names = ["", ""] }) {
  const W = width, L = labelW, R = 80, T = 8, H = T + rows.length * rowH + 24;
  const vals = rows.flatMap(r => [r.a, r.b]).filter(v => v != null && Number.isFinite(v));
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const pad = (hi - lo) * .05 || 1; lo -= pad; hi += pad;
  const X = v => L + (v - lo) / (hi - lo) * (W - L - R);
  return `<div class="chart"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="dumbbell chart">
    ${ticks(lo, hi, 5).map(v => `<line class="gridl" x1="${X(v)}" x2="${X(v)}" y1="${T}" y2="${H - 22}"/><text x="${X(v)}" y="${H - 6}" text-anchor="middle">${fmt(v)}</text>`).join("")}
    ${rows.map((r, i) => {
      const cy = T + i * rowH + rowH / 2;
      return `<g data-tip="${esc(r.tip ?? `${r.label}\n${names[0]}: ${fmt(r.a)}\n${names[1]}: ${fmt(r.b)}`)}"><rect class="hit" x="0" y="${cy - rowH / 2}" width="${W}" height="${rowH}"/>
        <text x="${L - 12}" y="${cy + 4}" text-anchor="end" class="${r.bold ? "ink" : "ink2"}" style="font-size:12px;${r.bold ? "font-weight:700" : ""}">${esc(r.label)}</text>
        <line x1="${X(r.a)}" x2="${X(r.b)}" y1="${cy}" y2="${cy}" style="stroke:var(--line-2)" stroke-width="5" stroke-linecap="round"/>
        <circle cx="${X(r.a)}" cy="${cy}" r="6" style="fill:${colors[0]};stroke:var(--panel)" stroke-width="2"/>
        <circle cx="${X(r.b)}" cy="${cy}" r="6" style="fill:${colors[1]};stroke:var(--panel)" stroke-width="2"/>
        <text x="${Math.max(X(r.a), X(r.b)) + 12}" y="${cy + 4}" class="ink" style="font-weight:600">${esc(r.sub ?? "")}</text></g>`;
    }).join("")}
  </svg></div>`;
}
