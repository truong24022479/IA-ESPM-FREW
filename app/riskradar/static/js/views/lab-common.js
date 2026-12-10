// Shared pieces of the Hành trình khai phá pages: chapter hero, findings, source links, model names.
import { esc, fmt } from "../lib.js";

export const CHAPTERS = [
  { id: "data", n: 1, title: "Dữ liệu & ký hiệu hóa", nb: "01_du_lieu_va_ky_hieu_hoa.ipynb", src: ["data_io.py", "symbolize.py", "sequences.py"] },
  { id: "mining", n: 2, title: "Thuật toán khai phá & hiệu năng", nb: "02_khai_pha_chuoi.ipynb", src: ["miner.py", "scalability.py"] },
  { id: "contrast", n: 3, title: "Thống kê tương phản & ESP", nb: "03_thong_ke_tuong_phan.ipynb", src: ["contrast.py", "models.py"] },
  { id: "models", n: 4, title: "So sánh mô hình & ablation", nb: "04_mo_hinh_va_ablation.ipynb", src: ["models.py", "evaluate.py", "pipeline.py", "protocol.py", "extended.py"] },
  { id: "experiments", n: 5, title: "Phân tích sâu E1–E6, E9–E11", nb: "05_thuc_nghiem_E1_E6.ipynb", src: ["experiments.py", "factorial.py", "extended.py"] },
];

export const MODEL_VI = {
  "B1 Logit-Ratios": "Logistic trên 12 tỷ số",
  "B2 GBDT-Raw+Lags": "GBDT trên tỷ số + độ trễ",
  "B3 GBDT-IndNorm+Lags": "GBDT trên tỷ số chuẩn hóa theo ngành",
  "B4 GBDT-Raw+IndNorm": "GBDT tỷ số thô + chuẩn hóa ngành",
  "M1 G-ESP (CAEP)": "CAEP trên ESP toàn thị trường",
  "M2 IA-ESP (CAEP)": "CAEP trên ESP theo ngành",
  "M3 IA-ESP-LR": "Logistic trên đặc trưng ESP theo ngành",
  "M4 Hybrid (B4+IA-ESP)": "GBDT B4 + đặc trưng ESP",
  "Pooled ESP-LR": "Logistic trên ESP khai phá gộp",
  "HB-ESP-LR": "Back-off phân cấp (E5)",
};
export const code = m => String(m).split(" ")[0];
export const isESP = m => /^M|ESP/.test(m);
export const modelColor = (m, deployed) => m === deployed ? "var(--accent)" : isESP(m) ? "var(--c2)" : "var(--bar-neutral)";

const NB_BASE = "research/notebooks/";

/** Chapter hero: number, title, research question, key findings and where the code lives. */
export function labHero(id, { question, findings = [], kpis = [] }) {
  const c = CHAPTERS.find(x => x.id === id);
  const i = CHAPTERS.indexOf(c);
  return `<section class="hero lab-hero">
    <div class="row between wrap" style="align-items:flex-start;gap:24px">
      <div style="flex:1;min-width:320px">
        <div class="row" style="gap:10px"><span class="lab-tag">Hành trình khai phá</span><span class="eyebrow">Chương ${c.n}/${CHAPTERS.length}</span></div>
        <div class="hero-title" style="font-size:36px"><span class="chapter-n">${c.n}</span>${esc(c.title)}</div>
        <div class="hero-sub">${question}</div>
      </div>
      <div class="lab-src">
        <div class="eyebrow" style="margin-bottom:8px">Mã nguồn & notebook</div>
        <div class="mono small"><span class="faint">${NB_BASE}</span>${esc(c.nb)}</div>
        ${c.src.map(s => `<div class="mono small"><span class="faint">research/iaesp/</span>${esc(s)}</div>`).join("")}
      </div>
    </div>
    ${kpis.length ? `<div class="grid g-4" style="margin-top:22px;gap:14px">${kpis.map(k => `<div class="lab-kpi"><div class="label">${k.label}</div><div class="value">${k.value}</div>${k.foot ? `<div class="foot">${k.foot}</div>` : ""}</div>`).join("")}</div>` : ""}
    ${findings.length ? `<div class="findings">${findings.map((f, j) => `<div class="finding"><span class="fn">${j + 1}</span><div>${f}</div></div>`).join("")}</div>` : ""}
    <div class="row between" style="margin-top:20px">
      ${i > 0 ? `<a class="chap-link" href="#/lab/${CHAPTERS[i - 1].id}">← ${CHAPTERS[i - 1].n}. ${esc(CHAPTERS[i - 1].title)}</a>` : "<span></span>"}
      ${i < CHAPTERS.length - 1 ? `<a class="chap-link" href="#/lab/${CHAPTERS[i + 1].id}">${CHAPTERS[i + 1].n}. ${esc(CHAPTERS[i + 1].title)} →</a>` : "<span></span>"}
    </div>
  </section>`;
}

/** A panel with a numbered section title (e.g. "2.3") and an optional "nhận xét" note. */
export function section(num, title, hint, body, note) {
  return `<div class="panel">
    <div class="panel-head"><div><h2><span class="sec-n">${num}</span>${title}</h2>${hint ? `<p class="hint">${hint}</p>` : ""}</div></div>
    ${body}
    ${note ? `<div class="note"><b>Nhận xét.</b> ${note}</div>` : ""}
  </div>`;
}

export const check = ok => ok ? `<span class="pill ok"><span class="dot"></span>trùng khớp</span>` : `<span class="pill risk"><span class="dot"></span>khác</span>`;
export const ci = (lo, hi, d = 3) => `<span class="faint">[${fmt.num(lo, d)}; ${fmt.num(hi, d)}]</span>`;
export const sig = (lo, hi) => lo > 0 ? `<span class="pill ok">có ý nghĩa, dương</span>` : hi < 0 ? `<span class="pill risk">có ý nghĩa, âm</span>` : `<span class="pill">không có ý nghĩa</span>`;
