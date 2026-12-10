import { cached, chainHTML, esc, fmt, setHeader, stratumLabel, typeLabel, typePill } from "../lib.js";
import { hbars, lineChart, stackedBars, supportScatter } from "../charts.js";
import { labHero, section } from "./lab-common.js";

const TYPE_COLOR = { "industry-specific": "var(--c2)", shared: "var(--accent)", universal: "var(--c3)", "pooled-only": "var(--c4)" };
const TYPES = ["industry-specific", "shared", "universal", "pooled-only"];

export default async function labContrast(el) {
  const d = await cached("/api/lab/contrast");
  setHeader("Lab · Thống kê tương phản", "Từ mẫu phổ biến đến mẫu tuần tự nổi trội (ESP) có ý nghĩa thống kê");
  const ex = d.example, f = d.funnel, sh = d.shrink;
  const productiveDrop = f[2].pairs - f[3].pairs;
  const sel = d.selection || [];
  const Ws = [...new Set(sel.map(r => r.window))].sort(), rhos = [...new Set(sel.map(r => r.min_gr))].sort((a, b) => a - b);
  const best = sel.reduce((a, r) => (r["PR-AUC"] > (a?.["PR-AUC"] ?? -1) ? r : a), null);
  const prs = sel.map(r => r["PR-AUC"]), pmin = Math.min(...prs), pmax = Math.max(...prs);

  el.innerHTML = `<div class="stack">
  ${labHero("contrast", {
    question: `Một mẫu phổ biến chưa chắc là tín hiệu cảnh báo: nó có thể phổ biến ở cả DN khỏe mạnh. Cần đo mức "nổi trội" ở DN sắp phá sản, kiểm soát phát hiện sai giữa ${fmt.int(d.n_patterns * d.n_strata)} phép kiểm định, và loại mẫu dư thừa.`,
    kpis: [
      { label: "Cặp (mẫu, tầng) phổ biến", value: fmt.int(f[0].pairs), foot: `${fmt.int(d.n_patterns)} mẫu × ${d.n_strata} tầng` },
      { label: "ESP sau mọi bộ lọc", value: fmt.int(d.n_esp), foot: `${fmt.int(d.n_unique)} mẫu khác nhau` },
      { label: "Riêng một ngành", value: fmt.int(d.by_type["industry-specific"] || 0), foot: "chỉ nổi trội ở đúng 1 ngành" },
      { label: "Phổ quát", value: fmt.int(d.by_type.universal || 0), foot: "nổi trội như nhau mọi ngành (Cochran Q)" },
    ],
    findings: [
      `Hầu hết mẫu phổ biến ở DN phá sản đã có GR ≥ ${fmt.num(d.min_gr, 1)} và q ≤ ${d.alpha}: điều kiện min_sup trên lớp dương vốn đã chọn mẫu đặc trưng. Bộ lọc mạnh nhất là <b>tính "productive"</b>, loại ${fmt.int(productiveDrop)} cặp (${fmt.pct(productiveDrop / f[2].pairs, 0)}) không mạnh hơn mẫu con của chính nó.`,
      `Shrinkage Bayes kéo support của ngành nhỏ về phía toàn thị trường: ở ${esc(sh.stratum)} (${sh.n_pos} cửa sổ dương huấn luyện) GR giảm khoảng ${fmt.pct(1 - avg(sh.rows.map(r => r.gr / r.raw_gr)), 0)}, giảm "may mắn" do mẫu nhỏ.`,
      best ? `Chọn trên tập kiểm định: W = ${best.window}, ρ = ${fmt.num(best.min_gr, 1)} cho PR-AUC cao nhất (${fmt.num(best["PR-AUC"])}). Tập test không tham gia lựa chọn.` : "",
    ].filter(Boolean),
  })}

  <div class="grid g-main">
    ${section("3.1", "Công thức", "Với mẫu P và tầng g (một ngành hoặc toàn thị trường):",
      `<div class="formula">
        <div><span class="fx">supp⁺<sub>g</sub>(P)</span> = |{chuỗi phá sản trong g chứa P}| / n⁺<sub>g</sub></div>
        <div><span class="fx">GR<sub>g</sub>(P)</span> = supp⁺<sub>g</sub>(P) / supp⁻<sub>g</sub>(P) <span class="faint">(growth rate, Dong & Li 1999)</span></div>
        <div><span class="fx">shrinkage</span>: s<sub>g</sub> = (count<sub>g</sub> + m · s<sub>ALL</sub>) / (n<sub>g</sub> + m), m = ${fmt.num(d.shrink_m, 0)}</div>
        <div><span class="fx">ý nghĩa</span>: Fisher một phía mỗi (P, g), Benjamini–Hochberg trên <i>mọi</i> phép thử, q ≤ ${d.alpha}</div>
        <div><span class="fx">productive</span>: GR<sub>g</sub>(P) &gt; (1 + ${d.productive_margin}) · GR<sub>g</sub>(Q) với mọi mẫu con trực tiếp Q</div>
        <div><span class="fx">loại</span>: Cochran Q trên log-odds-ratio giữa các ngành → phổ quát / dùng chung / riêng ngành</div>
      </div>`)}
    ${section("3.2", `Ví dụ tính tay: ${esc(ex.pattern)}`, "Mẫu mạnh nhất ở tầng toàn thị trường, trên tập huấn luyện.",
      `<div class="calc">
        <div class="calc-row"><span>Chuỗi phá sản chứa mẫu</span><b class="tnum">${fmt.int(ex.count_pos)} / ${fmt.int(ex.n_pos)}</b><span class="tnum">supp⁺ = ${fmt.pct(ex.supp_pos)}</span></div>
        <div class="calc-row"><span>Chuỗi bình thường chứa mẫu</span><b class="tnum">${fmt.int(ex.count_neg)} / ${fmt.int(ex.n_neg)}</b><span class="tnum">supp⁻ = ${fmt.pct(ex.supp_neg)}</span></div>
        <div class="calc-row total"><span>Growth rate</span><b class="tnum">${fmt.num(ex.supp_pos, 3)} / ${fmt.num(ex.supp_neg, 3)}</b><span class="tnum" style="color:var(--risk)">GR = ${fmt.num(ex.gr, 2)}</span></div>
        <div class="calc-row"><span>q-value (BH)</span><b class="tnum">${fmt.sci(ex.q)}</b><span>${ex.q <= d.alpha ? "có ý nghĩa" : "không"}</span></div>
        <div class="calc-row"><span>Dị biệt giữa ngành (Cochran Q)</span><b class="tnum">p = ${fmt.sci(ex.p_het)}</b><span>${typePill(ex.type)}</span></div>
      </div>`,
      `Đòn bẩy tăng mạnh so với ngành xuất hiện ở ${fmt.pct(ex.supp_pos, 0)} chuỗi trước phá sản, gấp ${fmt.num(ex.gr, 1)} lần DN bình thường. Hiệu ứng khác nhau đáng kể giữa ngành (p dị biệt nhỏ), nên mẫu được xếp "${typeLabel(ex.type)}", không phải "mọi ngành".`)}
  </div>

  <div class="grid g-2">
    ${section("3.3", "Phễu lọc", "Số cặp (mẫu, tầng) còn lại sau mỗi bộ lọc, cộng trên mọi tầng.",
      `<div class="funnel">${f.map((s, i) => `<div class="fstep"><div class="row between"><span>${i ? "＋ " : ""}${esc(s.step === "frequent" ? "Phổ biến trong tầng" : s.step === "productive" ? "Productive (không dư thừa)" : s.step)}</span><b class="tnum">${fmt.int(s.pairs)}</b></div>
        <div class="fbar"><i style="width:${s.pairs / f[0].pairs * 100}%"></i></div>
        ${i ? `<div class="faint small">−${fmt.int(f[i - 1].pairs - s.pairs)} (${fmt.pct((f[i - 1].pairs - s.pairs) / f[i - 1].pairs, 1)})</div>` : ""}</div>`).join("")}</div>`,
      `Ngưỡng GR và FDR gần như không loại gì vì mẫu đã phổ biến ở lớp hiếm (dương) thì thường cũng nổi trội. Productivity là bộ lọc quyết định: nó loại những mẫu dài chỉ "ăn theo" mẫu con mạnh, vd. {LEV_up, X} khi X không thêm thông tin. Tuy vậy ablation (chương 4) cho thấy bỏ bộ lọc này lại tăng PR-AUC, nên "không dư thừa" về thống kê không đồng nghĩa với "vô ích" cho dự báo.`)}
    ${section("3.4", "Phân bố growth rate của ESP", "Số ESP theo khoảng GR (đã shrinkage).",
      stackedBars({ cats: d.gr_hist.map(b => b.hi ? `${fmt.num(b.lo, b.lo % 1 ? 1 : 0)}–${fmt.num(b.hi, 0)}` : `≥ ${fmt.num(b.lo, 0)}`), width: 560, height: 260, fmt: v => fmt.int(v),
        series: [{ name: "ESP", color: "var(--accent)", values: d.gr_hist.map(b => b.n) }] }),
      `Phần lớn ESP có GR 3–10: tổ hợp vài sự kiện đặc hiệu hơn nhiều so với một sự kiện đơn lẻ (lift ×2–3,5 ở chương 1).`)}
  </div>

  <div class="grid g-main">
    ${section("3.5", "Không gian support", `${fmt.int(d.scatter.length)} ESP lấy mẫu ngẫu nhiên. Đường chéo là GR không đổi; điểm càng lên trên-trái càng nổi trội.`,
      `<div class="legend" style="margin-bottom:6px">${TYPES.map(t => `<span><i style="background:${TYPE_COLOR[t]}"></i>${typeLabel(t)}</span>`).join("")}</div>
      ${supportScatter({ points: d.scatter.map(p => ({ x: p.supp_neg, y: p.supp_pos, color: TYPE_COLOR[p.type] || "var(--text-3)",
        tip: `${p.pattern}\n${stratumLabel(p.stratum)} · ${typeLabel(p.type)}\nsupp⁺ ${fmt.pct(p.supp_pos)} · supp⁻ ${fmt.pct(p.supp_neg)}\nGR ${fmt.num(p.gr, 2)}` })), width: 720, height: 420 })}`,
      `ESP riêng ngành (cam) tập trung ở vùng support thấp ở DN bình thường và GR rất cao: chúng nổi trội mạnh nhưng dựa trên ít ca. Đó là dấu hiệu của khả năng không lặp lại ngoài mẫu, đúng như E2 (chương 5) kiểm chứng.`)}
    ${section("3.6", "ESP theo tầng và loại", `Mỗi cột là một tầng: ${d.strata_type.map(r => `${abbr(r.stratum)} = ${esc(stratumLabel(r.stratum))}`).join(", ")}.`,
      stackedBars({ cats: d.strata_type.map(r => abbr(r.stratum)), width: 460, height: 300, fmt: v => fmt.int(v),
        series: TYPES.filter(t => d.strata_type[0][t] != null).map(t => ({ name: typeLabel(t), color: TYPE_COLOR[t], values: d.strata_type.map(r => r[t] || 0) })) })
      + `<div class="legend" style="margin-top:6px">${TYPES.map(t => `<span><i style="background:${TYPE_COLOR[t]}"></i>${typeLabel(t)}</span>`).join("")}</div>`,
      stratumNote(d.strata_type))}
  </div>

  ${section("3.7", `Shrinkage ở ngành nhỏ nhất: ${esc(sh.stratum)}`, `${sh.n_pos} chuỗi phá sản huấn luyện. Support thô bị kéo về phía support toàn thị trường với độ mạnh m = ${fmt.num(d.shrink_m, 0)}.`,
    `<div class="table-wrap"><table class="t"><thead><tr><th>Mẫu</th><th class="num">supp⁺ thô</th><th class="num">supp⁺ toàn TT</th><th class="num">supp⁺ shrink</th><th class="num">GR thô</th><th class="num">GR shrink</th></tr></thead><tbody>
    ${sh.rows.map(r => `<tr><td>${chainHTML(r.pattern)}</td><td class="num">${fmt.pct(r.raw_supp_pos)}</td><td class="num faint">${fmt.pct(r.pooled_supp_pos)}</td><td class="num"><b>${fmt.pct(r.supp_pos)}</b></td>
      <td class="num faint">${fmt.num(r.raw_gr, 2)}</td><td class="num"><b>${fmt.num(r.gr, 2)}</b></td></tr>`).join("")}</tbody></table></div>`,
    `Với ${sh.n_pos} ca, một vài chuỗi thay đổi đủ làm support nhảy nhiều điểm phần trăm. Shrinkage là ước lượng hậu nghiệm Beta–Binomial: tầng càng nhỏ, càng tin vào toàn thị trường. Ablation cho thấy bỏ shrinkage làm PR-AUC giảm (chương 4).`)}

  ${sel.length ? `<div class="grid g-2">
    ${section("3.8", "Chọn W và ρ trên tập kiểm định", "PR-AUC kiểm định của M3 (ESP-LR) trên lưới W × ρ.",
      `<div class="table-wrap"><table class="t heat"><thead><tr><th>W \\ ρ</th>${rhos.map(r => `<th class="num">${fmt.num(r, 1)}</th>`).join("")}</tr></thead><tbody>
      ${Ws.map(w => `<tr><td><b>W = ${w}</b></td>${rhos.map(r => { const c = sel.find(x => x.window === w && x.min_gr === r); const v = c?.["PR-AUC"]; const a = v == null ? 0 : (v - pmin) / ((pmax - pmin) || 1);
        return `<td class="num" style="background:color-mix(in srgb, var(--accent) ${Math.round(a * 55)}%, transparent);${c === best ? "outline:2px solid var(--accent);outline-offset:-2px;font-weight:700" : ""}" data-tip="${esc(`W = ${w}, ρ = ${r}\nPR-AUC kiểm định ${fmt.num(v)}\n${fmt.int(c?.n_esp)} ESP`)}">${fmt.num(v)}</td>`; }).join("")}</tr>`).join("")}</tbody></table></div>`,
      `Cửa sổ ngắn (W = ${best.window}) tốt nhất: tín hiệu nằm ở 2–3 năm cuối; cửa sổ dài thêm năm cũ ít thông tin và giảm số DN đủ lịch sử. ρ thay đổi ít vì đa số ESP có GR vượt xa ngưỡng.`)}
    ${d.topk ? section("3.9", "Số ESP mỗi ngành (top-k)", "PR-AUC kiểm định khi giữ k ESP mạnh nhất mỗi tầng làm đặc trưng.",
      lineChart({ xs: d.topk.map(r => r.top_k), fmtX: v => v, fmtY: v => fmt.num(v, 2), xLabel: "top-k", yLabel: "PR-AUC kiểm định",
        series: [{ name: "PR-AUC", color: "var(--accent)", values: d.topk.map(r => r["PR-AUC"]) }], width: 560, height: 260, labels: false }),
      `Chọn k trên tập kiểm định; ít ESP quá thì thiếu tín hiệu, nhiều quá thì đưa vào mẫu yếu của ngành nhỏ.`) : ""}
  </div>` : ""}

  ${section("3.10", "ESP mạnh nhất của từng ngành", "3 ESP mạnh nhất (theo strength CAEP) mỗi ngành.",
    `<div class="table-wrap"><table class="t"><thead><tr><th>Ngành</th><th>Mẫu</th><th class="num">supp⁺</th><th class="num">supp⁻</th><th class="num">GR</th><th>Loại</th></tr></thead><tbody>
    ${d.top_industry.map((r, i, a) => `<tr><td>${i === 0 || a[i - 1].stratum !== r.stratum ? `<b>${esc(r.stratum)}</b>` : ""}</td><td>${chainHTML(r.pattern)}</td><td class="num">${fmt.pct(r.supp_pos, 0)}</td><td class="num">${fmt.pct(r.supp_neg, 0)}</td><td class="num"><b>${fmt.num(r.gr, 1)}</b></td><td>${typePill(r.type)}</td></tr>`).join("")}</tbody></table></div>`)}
  </div>`;
}

function stratumNote(rows) {
  const tot = rows.filter(r => r.stratum !== "ALL").map(r => ({ s: r.stratum, n: TYPES.reduce((a, t) => a + (r[t] || 0), 0), spec: r["industry-specific"] || 0 }))
    .sort((a, b) => b.n - a.n);
  const hi = tot[0], lo = tot.at(-1);
  return `Số ESP chênh nhau rất lớn giữa các tầng: từ ${fmt.int(lo.n)} (${esc(lo.s)}) đến ${fmt.int(hi.n)} (${esc(hi.s)}, trong đó ${fmt.pct(hi.spec / hi.n, 0)} là riêng ngành). Tầng có ít cửa sổ dương có ngưỡng need thấp (chương 2) nên dễ sinh nhiều mẫu "nổi trội" dựa trên vài chục chuỗi.`;
}

const avg = a => a.reduce((x, y) => x + y, 0) / a.length;

// three-letter column labels for the eleven strata (the hint spells them out)
function abbr(s) {
  return s === "ALL" ? "ALL" : s.replace(/[^A-Za-z]/g, "").slice(0, 3);
}
