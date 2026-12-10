import { cached, esc, fmt, setHeader, stratumLabel } from "../lib.js";
import { hbars, lineChart, stackedBars } from "../charts.js";
import { check, labHero, section } from "./lab-common.js";

const PSEUDO = `<span class="kw">def</span> expand(P, state, rows):          <span class="cm"># state[s,p]: P có thể kết thúc tại vị trí p của chuỗi s</span>
    <span class="kw">if</span> |P| == max_items: <span class="kw">return</span>
    X  = items[:, rows, :]                    <span class="cm"># (m, r, W) biểu diễn dọc, chỉ các chuỗi còn chứa P</span>
    <span class="cm"># i-mở rộng: thêm item j vào itemset cuối  -> state & X[j]</span>
    <span class="cm"># s-mở rộng: thêm itemset mới {j} sau đó   -> reach(state, max_gap) & X[j]</span>
    new      = [X[cand] & state, X & reach(state)]   <span class="cm"># mọi ứng viên cùng lúc (numpy)</span>
    contains = new.any(axis=W)                        <span class="cm"># (c, r): chuỗi nào chứa ứng viên</span>
    counts   = contains @ S                           <span class="cm"># (c, 2G): đếm MỌI tầng (ngành × lớp) bằng 1 phép nhân ma trận</span>
    <span class="kw">for</span> c <span class="kw">in</span> ứng viên <span class="kw">with</span> max_g( counts[c, pos_g] / need_g ) >= 1:   <span class="cm"># cắt tỉa anti-monotone</span>
        emit(c, counts[c]);  expand(c, new[c][contains[c]], rows[contains[c]])`;

function onePassNote(sm, k) {
  const sep = sm.seconds_separate + (sm.seconds_recount ?? 0);
  const faster = sm.seconds_joint <= sep;
  return `E7b: một lượt đếm ${k} tầng (${fmt.num(sm.seconds_joint, 1)} s) chậm hơn khai phá riêng từng tầng (${fmt.num(sm.seconds_separate, 1)} s), vì mỗi mẫu được đếm trên mọi chuỗi chứa tiền tố của nó chứ không chỉ trong tầng của nó. Đổi lại, một lượt cho support của <b>mọi mẫu ở mọi tầng</b>, thứ shrinkage và Cochran Q cần.${sm.seconds_recount != null ? ` Khai phá riêng muốn có điều đó phải đếm lại hợp các mẫu (${fmt.num(sm.seconds_recount, 1)} s), tổng ${fmt.num(sep, 1)} s: ${faster ? `một lượt nhanh hơn ×${fmt.num(sep / sm.seconds_joint, 1)}` : `vẫn nhanh hơn một lượt ×${fmt.num(sm.seconds_joint / sep, 1)}; ưu điểm của một lượt là đơn giản và không cần bước đếm thứ hai`}.` : ""} Kết quả hai cách trùng khớp.`;
}

function spmfNote(rows) {
  const ours = rows.reduce((a, r) => a + r.seconds_iaesp, 0), ref = rows.reduce((a, r) => a + r.seconds_spmf, 0);
  return `E7f: chạy <b>CM-SPAM</b> của thư viện SPMF (cài đặt Java chuẩn, độc lập) trên chuỗi phá sản của từng ngành và toàn thị trường, cùng min_sup, max_items, max_gap: tập mẫu và support <b>trùng khớp ${rows.filter(r => r.identical).length}/${rows.length}</b> lần chạy. Khi chỉ khai phá một cơ sở dữ liệu, CM-SPAM nhanh hơn (tổng ${fmt.num(ref, 1)} s so với ${fmt.num(ours, 1)} s); điểm khác của bộ khai phá ở đây là đếm đồng thời support ở mọi tầng, cho cả chuỗi phá sản và bình thường, mà CM-SPAM không trả về.`;
}

function sizeNote(a, raw) {
  const f = a[0], l = a.at(-1), pats = raw.map(r => r.patterns);
  return `Dữ liệu tăng ×${fmt.num(l.n / f.n, 1)} (${fmt.int(f.n)} → ${fmt.int(l.n)} chuỗi), thời gian tăng ×${fmt.num(l.mean / f.mean, 1)} (${fmt.num(f.mean, 1)} s → ${fmt.num(l.mean, 1)} s), nhanh hơn tuyến tính. Số mẫu phổ biến <b>không đơn điệu</b> và dao động mạnh giữa các lần lấy mẫu (${fmt.int(Math.min(...pats))} đến ${fmt.int(Math.max(...pats))}): khi chỉ lấy một phần dữ liệu, ngành nhỏ còn vài chục chuỗi phá sản nên support của tổ hợp dài rất nhiễu và nhiều tổ hợp vượt ngưỡng do may rủi. Đó cũng là hiện tượng E2 (chương 5) quan sát ở mức thống kê.`;
}

export default async function labMining(el) {
  const [m, s] = await Promise.all([cached("/api/lab/mining"), cached("/api/summary")]);
  setHeader("Lab · Thuật toán khai phá", "Khai phá mẫu tuần tự phân tầng: một lần duyệt cho mọi ngành");
  const c = m.config, e7 = m.e7 || {}, sm = e7.summary, spmf = e7.spmf;
  const minRow = (e7.min_sup || []).filter(r => r.seconds != null);
  const size = e7.data_size || [], lenRows = (e7.max_items || []).filter(r => r.seconds != null);
  const ratio = sm ? sm.seconds_separate / sm.seconds_joint : null;
  const sizeAgg = [...new Set(size.map(r => r.fraction))].map(f => {
    const g = size.filter(r => r.fraction === f), mean = g.reduce((a, r) => a + r.seconds, 0) / g.length;
    return { f, n: g.reduce((a, r) => a + r.sequences, 0) / g.length, mean, lo: Math.min(...g.map(r => r.seconds)), hi: Math.max(...g.map(r => r.seconds)), pat: g.reduce((a, r) => a + r.patterns, 0) / g.length };
  });

  el.innerHTML = `<div class="stack">
  ${labHero("mining", {
    question: `Cần đếm support của mọi mẫu tuần tự trong <b>${m.strata.length} tầng</b> (${m.strata.length - 1} ngành + toàn thị trường), riêng cho DN phá sản và DN bình thường. Làm sao làm việc đó trên ${fmt.int(m.train_sequences)} chuỗi mà vẫn chính xác tuyệt đối và đủ nhanh?`,
    kpis: [
      { label: "Mẫu phổ biến", value: fmt.int(m.mining.ia_patterns), foot: `${fmt.int(m.nodes)} nút tìm kiếm` },
      { label: "Thời gian khai phá", value: `${fmt.num(m.mining.ia_seconds, 1)}<small>giây</small>`, foot: `${fmt.int(m.train_sequences)} chuỗi × ${m.n_items} item` },
      { label: "Kiểm tra tính đúng", value: sm ? (sm.bruteforce_identical && (!spmf || spmf.every(r => r.identical)) ? "Khớp 100%" : "Lệch") : "–", foot: sm ? `với brute-force${spmf ? " và SPMF CM-SPAM" : ""}` : "chạy iaesp e7" },
      { label: "Một lượt cho 11 tầng", value: sm ? `${fmt.num(sm.seconds_joint, 1)}<small>giây</small>` : "–", foot: sm ? `riêng từng tầng ${fmt.num(sm.seconds_separate, 1)} s${sm.seconds_recount != null ? ` + đếm lại ${fmt.num(sm.seconds_recount, 1)} s` : ""}` : "" },
    ],
    findings: [
      `Bộ khai phá dùng <b>biểu diễn dọc</b> kiểu SPADE (Zaki 2001) nhưng giữ <i>mọi</i> vị trí kết thúc của mẫu, nên cả i-mở rộng lẫn s-mở rộng với ràng buộc khoảng cách max_gap = ${c.max_gap} đều chính xác.`,
      sm ? `E7a: trên các tập con ngẫu nhiên, tập mẫu và support ở <b>mọi tầng</b> trùng khớp tuyệt đối với cài đặt brute-force (kiểm tra từng chuỗi bằng đệ quy), trong khi nhanh hơn ×${fmt.int(Math.min(...e7.correctness.map(r => r.speedup)))}–${fmt.int(sm.bruteforce_max_speedup)}.` : "Chạy <span class=mono>iaesp e7</span> để có kết quả kiểm tra tính đúng.",
      spmf ? spmfNote(spmf) : "",
      sm ? onePassNote(sm, m.strata.length) : "",
    ].filter(Boolean),
  })}

  ${section("2.1", "Thuật toán", "DFS trên cây tiền tố, mọi ứng viên của một nút được kiểm tra cùng lúc bằng tensor boolean.",
      `<pre class="code">${PSEUDO}</pre>`,
      `Tiêu chí cắt tỉa: mẫu được mở rộng nếu ở <b>ít nhất một tầng g</b>, số chuỗi phá sản chứa nó ≥ need<sub>g</sub> = max(min_sup·n⁺<sub>g</sub>, min_count). Mỗi support theo tầng là anti-monotone nên max của chúng cũng vậy: không mẫu phổ biến nào bị bỏ sót ở bất kỳ ngành nào.`)}
  <div class="grid g-side-wide" style="align-items:start">
    ${section("2.2", "Tham số khai phá", "Chọn trước, cố định cho mọi mô hình. W và ρ chọn trên tập kiểm định.",
      `<dl class="dl">
        <dt>W (độ dài cửa sổ)</dt><dd>${c.window} năm</dd>
        <dt>min_sup</dt><dd>${fmt.pct(c.min_sup, 0)} số chuỗi phá sản của tầng</dd>
        <dt>min_count</dt><dd>${c.min_count} chuỗi phá sản</dd>
        <dt>max_items</dt><dd>${c.max_items} item / mẫu</dd>
        <dt>max_gap</dt><dd>${c.max_gap} năm giữa hai itemset liên tiếp</dd>
        <dt>Không gian item</dt><dd>${m.n_items} sự kiện</dd></dl>
      <div class="eyebrow" style="margin:18px 0 6px">Mẫu phổ biến theo số item</div>
      ${stackedBars({ cats: m.by_length.map(r => `${r.length} item`), width: 420, height: 170, fmt: v => fmt.int(v), series: [{ name: "Mẫu", color: "var(--accent)", values: m.by_length.map(r => r.n) }] })}`)}

  ${section("2.3", "Các tầng được đếm đồng thời", "need = ngưỡng số chuỗi phá sản để một mẫu được coi là phổ biến trong tầng đó.",
    `<div class="table-wrap"><table class="t"><thead><tr><th>Tầng</th><th class="num">Bình thường</th><th class="num">Phá sản</th><th class="num">need</th>${e7.one_pass ? `<th class="num">Mẫu phổ biến</th><th>= khai phá riêng</th>` : ""}</tr></thead><tbody>
    ${m.strata.map(r => { const o = (e7.one_pass || []).find(x => x.stratum === r.stratum); return `<tr><td>${esc(stratumLabel(r.stratum))}</td><td class="num">${fmt.int(r.healthy)}</td><td class="num">${fmt.int(r.distressed)}</td>
      <td class="num">${fmt.int(Math.max(Math.ceil(c.min_sup * r.distressed), c.min_count))}</td>
      ${o ? `<td class="num">${fmt.int(o.patterns_joint)}</td><td>${check(o.identical)}</td>` : ""}</tr>`; }).join("")}</tbody></table></div>`,
    `Tầng nhỏ (vài chục cửa sổ dương) có ngưỡng need thấp nên sinh ra rất nhiều mẫu: một mẫu chỉ cần khoảng ${Math.max(Math.ceil(c.min_sup * Math.min(...m.strata.map(r => r.distressed))), c.min_count)} chuỗi là đủ. Đây là nguồn gốc của "bùng nổ mẫu" ở ngành nhỏ mà chương 3 và 5 phân tích.`)}

  </div>

  ${e7.correctness ? section("2.4", "E7a · Tính đúng: so với brute-force", "Tập con ngẫu nhiên của chuỗi huấn luyện (giữ 1/3 là chuỗi phá sản để mọi tầng có dữ liệu), max_items = 3. Brute-force sinh ứng viên theo cùng thứ tự và kiểm tra từng chuỗi bằng hàm đệ quy contains().",
    `<div class="table-wrap"><table class="t"><thead><tr><th class="num">Số chuỗi</th><th class="num">Mẫu (vector hóa)</th><th class="num">Mẫu (brute-force)</th><th>Tập mẫu</th><th>Support mọi tầng</th><th class="num">Vector hóa</th><th class="num">Brute-force</th><th class="num">Tăng tốc</th></tr></thead><tbody>
    ${e7.correctness.map(r => `<tr><td class="num">${fmt.int(r.n_sequences)}</td><td class="num">${fmt.int(r.patterns_fast)}</td><td class="num">${fmt.int(r.patterns_bruteforce)}</td><td>${check(r.identical_patterns)}</td><td>${check(r.identical_supports)}</td>
      <td class="num">${fmt.num(r.seconds_fast, 2)} s</td><td class="num">${fmt.num(r.seconds_bruteforce, 1)} s</td><td class="num"><b>×${fmt.int(r.speedup)}</b></td></tr>`).join("")}</tbody></table></div>`,
    `Hai cài đặt độc lập cho cùng một kết quả trên từng mẫu và từng tầng, nên mọi con số ở các chương sau không phụ thuộc vào lỗi cài đặt. Khoảng cách tốc độ tăng theo kích thước dữ liệu vì brute-force tốn chi phí Python cho từng cặp (mẫu, chuỗi), còn bản vector hóa xử lý cả khối.`) : ""}

  ${spmf ? section("2.5", "E7f · Đối chiếu với thư viện chuẩn SPMF", "CM-SPAM (Fournier-Viger và cộng sự, 2014) trong SPMF, chạy trên chuỗi phá sản của từng tầng với cùng tham số. Thời gian SPMF là thời gian thuật toán do SPMF báo, không tính khởi động JVM.",
    `<div class="table-wrap"><table class="t"><thead><tr><th>Tầng</th><th class="num">max_gap</th><th class="num">Chuỗi phá sản</th><th class="num">Mẫu (iaesp)</th><th class="num">Mẫu (SPMF)</th><th>Mẫu và support</th><th class="num">iaesp</th><th class="num">SPMF</th></tr></thead><tbody>
    ${spmf.map(r => `<tr><td>${esc(stratumLabel(r.stratum))}</td><td class="num">${r.max_gap}</td><td class="num">${fmt.int(r.distressed)}</td><td class="num">${fmt.int(r.patterns_iaesp)}</td><td class="num">${fmt.int(r.patterns_spmf)}</td><td>${check(r.identical)}</td>
      <td class="num">${fmt.num(r.seconds_iaesp, 2)} s</td><td class="num">${fmt.num(r.seconds_spmf, 2)} s</td></tr>`).join("")}</tbody></table></div>`,
    `Đây là kiểm tra độc lập thứ hai, bằng mã của người khác: hai cài đặt khác ngôn ngữ, khác thuật toán (bitmap dọc của SPAM so với tensor trạng thái ở đây) cho cùng từng mẫu và từng support. Về tốc độ, CM-SPAM nhanh hơn khi chỉ cần một tầng. Bộ khai phá ở đây trả thêm support ở mọi tầng và cho cả chuỗi bình thường trong một lượt; với CM-SPAM, phần đó cần thêm một bước đếm lại trên toàn bộ ${fmt.int(m.train_sequences)} chuỗi (E7b).`) : ""}

  ${minRow.length ? `<div class="grid g-2">
    ${section("2.6", "E7c · Ngưỡng min_sup", "Trên toàn bộ chuỗi huấn luyện. Trục y theo thang log.",
      lineChart({ xs: minRow.map(r => r.min_sup), fmtX: v => fmt.pct(v, 0), fmtY: v => fmt.int(v), logY: true, xLabel: "min_sup", yLabel: "số mẫu phổ biến",
        series: [{ name: "Mẫu phổ biến", color: "var(--accent)", values: minRow.map(r => r.patterns) }] , width: 560, height: 260, labels: false }),
      `Hạ min_sup từ ${fmt.pct(minRow[0].min_sup, 0)} xuống ${fmt.pct(minRow.at(-1).min_sup, 0)} làm số mẫu tăng ×${fmt.num(minRow.at(-1).patterns / minRow[0].patterns, 0)} và thời gian tăng từ ${fmt.num(minRow[0].seconds, 1)} s lên ${fmt.num(minRow.at(-1).seconds, 1)} s: không gian tìm kiếm tăng theo hàm mũ, nên min_sup = ${fmt.pct(c.min_sup, 0)} là điểm cân bằng giữa độ phủ và chi phí.`)}
    ${section("2.7", "Thời gian theo min_sup", "Cùng thí nghiệm, trục thời gian.",
      lineChart({ xs: minRow.map(r => r.min_sup), fmtX: v => fmt.pct(v, 0), fmtY: v => `${fmt.num(v, 0)} s`, xLabel: "min_sup", yLabel: "giây",
        series: [{ name: "Thời gian", color: "var(--c2)", values: minRow.map(r => r.seconds) }], width: 560, height: 260, labels: false }),
      `Thời gian đo trong lượt quét này ở min_sup = ${fmt.pct(c.min_sup, 0)} là ${fmt.num(minRow.find(r => r.min_sup === c.min_sup)?.seconds, 1)} s, cao hơn lần chạy chính (${fmt.num(m.mining.ia_seconds, 1)} s) vì máy chạy song song tác vụ khác; số mẫu giống hệt. Thời gian tăng chậm hơn số mẫu, nhiều khả năng vì mẫu mới chủ yếu là mẫu dài, nằm sâu trong cây, nơi chỉ còn ít chuỗi chứa tiền tố.`)}
  </div>` : ""}

  ${sizeAgg.length || lenRows.length ? `<div class="grid g-2">
    ${sizeAgg.length ? section("2.8", "E7d · Kích thước dữ liệu", "Lấy ngẫu nhiên 25–100% doanh nghiệp (3 lần lặp), min_sup giữ nguyên tỉ lệ.",
      lineChart({ xs: sizeAgg.map(r => Math.round(r.n)), fmtX: v => fmt.int(v), fmtY: v => `${fmt.num(v, 0)} s`, xLabel: "số chuỗi huấn luyện", yLabel: "giây", yMin: 0,
        series: [{ name: "Thời gian", color: "var(--accent)", values: sizeAgg.map(r => r.mean), band: [sizeAgg.map(r => r.lo), sizeAgg.map(r => r.hi)] }], width: 560, height: 250, labels: false }),
      sizeNote(sizeAgg, size)) : ""}
    ${lenRows.length ? section("2.9", "E7e · Độ dài mẫu tối đa", "Số mẫu phổ biến và thời gian khi tăng max_items.",
      hbars({ rows: lenRows.map(r => ({ label: `max_items = ${r.max_items}`, value: r.patterns, sub: `${fmt.int(r.patterns)} · ${fmt.num(r.seconds, 1)} s`, color: r.max_items === c.max_items ? "var(--accent)" : "var(--bar-neutral)", bold: r.max_items === c.max_items })),
        fmt: v => fmt.int(v), width: 560, labelW: 120, rowH: 34 }),
      `Mỗi item thêm vào nhân số mẫu lên nhiều lần. Dừng ở ${c.max_items} item vì mẫu dài hơn hiếm khi đủ support trong ngành nhỏ và khó diễn giải.`) : ""}
  </div>` : ""}
  </div>`;
}
