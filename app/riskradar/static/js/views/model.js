import { cached, esc, fmt, ICON, setHeader } from "../lib.js";

export default async function model(el) {
  const [s, m] = await Promise.all([cached("/api/summary"), cached("/api/model")]);
  setHeader("Mô hình", "Mô hình đang chấm điểm và hiệu năng ngoài mẫu");
  const t = m.test, lift = t["PR-AUC"] / m.base_rate;
  const det = m.lead.filter(r => r.years_before > 0).sort((a, b) => a.years_before - b.years_before);
  const fa = m.lead.find(r => r.years_before === 0);
  const cfg = s.config;

  el.innerHTML = `<div class="stack">
  <section class="hero">
    <div class="grid" style="grid-template-columns:minmax(0,1fr) auto;gap:32px;align-items:center">
      <div>
        <div class="row wrap" style="gap:10px"><span class="eyebrow">Mô hình triển khai</span><span class="pill ok"><span class="dot"></span>Đang hoạt động</span></div>
        <div class="hero-title" style="font-size:36px">Gradient Boosting trên tỷ số tài chính</div>
        <div class="hero-sub">Học từ 12 tỷ số của 3 năm báo cáo gần nhất, mức thay đổi trong năm và mã ngành, để ước lượng xác suất doanh nghiệp nộp đơn phá sản trong ${cfg.horizon} năm tới.
          Đi kèm mỗi điểm số là các chuỗi tín hiệu ESP mà doanh nghiệp khớp. Đây là tín hiệu liên quan để đối chiếu, không phải đầu vào của mô hình.</div>
      </div>
      <div class="panel" style="padding:20px 24px;min-width:260px">
        <div class="eyebrow">Vì sao chọn mô hình này</div>
        <div style="font-size:15px;font-weight:600;margin:8px 0 6px">Ngang mô hình tốt nhất trên tập kiểm định, đơn giản hơn</div>
        <div class="faint small">kiểm định: ${fmt.num(m.valid_pr_auc)} so với ${fmt.num(m.valid_best_pr_auc)} của ${esc(m.valid_best_model.split(" ")[0])}; không cần khai phá mẫu khi chấm điểm</div>
      </div>
    </div>
  </section>

  <div class="grid g-4">
    <div class="panel kpi"><div class="label">PR-AUC (test)</div><div class="value">${fmt.num(t["PR-AUC"])}</div>
      <div class="foot">CI 95% [${fmt.num(t.ap_lo)}; ${fmt.num(t.ap_hi)}] · gấp ${fmt.num(lift, 1)} lần ngẫu nhiên</div></div>
    <div class="panel kpi"><div class="label">ROC-AUC (test)</div><div class="value">${fmt.num(t["ROC-AUC"])}</div>
      <div class="foot">CI 95% [${fmt.num(t.auc_lo)}; ${fmt.num(t.auc_hi)}]</div></div>
    <div class="panel kpi"><div class="label">Bắt được trong top 5% rủi ro</div><div class="value">${fmt.pct(t["Recall@5%"], 0)}</div>
      <div class="foot">trường hợp phá sản trong 2 năm tới nằm trong 5% DN rủi ro nhất · lift ×${fmt.num(t["Lift@5%"], 1)}</div></div>
    <div class="panel kpi"><div class="label">Báo động giả</div><div class="value">${fa ? fmt.pct(fa.detection_rate, 1) : "–"}</div>
      <div class="foot">DN không phá sản bị cảnh báo, ngưỡng ${fmt.pct(m.threshold)}</div></div>
  </div>

  <div class="grid g-2">
    <div class="panel">
      <div class="panel-head"><div><h2>Phát hiện sớm</h2><p class="hint">Tỉ lệ doanh nghiệp phá sản đã bị cảnh báo khi còn cách năm nộp đơn 1, 2, 3 năm (tập test).</p></div></div>
      ${det.map((r, i) => `<div style="padding:12px 0;${i ? "border-top:1px solid var(--line)" : ""}">
        <div class="row between"><span>Trước <b>${r.years_before}</b> năm</span><span class="tnum"><b style="font-size:20px">${fmt.pct(r.detection_rate, 0)}</b> <span class="faint small">của ${r.n} ca</span></span></div>
        <div class="meter risk" style="margin-top:10px;height:8px"><i style="width:${r.detection_rate * 100}%;animation-delay:${i * 120}ms"></i></div></div>`).join("")}
    </div>
    <div class="panel">
      <div class="panel-head"><div><h2>Dữ liệu và giao thức</h2><p class="hint">Chia theo thời gian, không trộn tương lai vào quá khứ.</p></div></div>
      <dl class="dl">
        <dt>Nguồn</dt><dd>DN niêm yết NYSE/NASDAQ, 1999–2018</dd>
        <dt>Nhãn</dt><dd>Nộp đơn phá sản trong ${cfg.horizon} năm sau năm quan sát</dd>
        ${s.split.map(x => `<dt>${esc({ train: "Huấn luyện", valid: "Kiểm định", test: "Test" }[x.split] || x.split)}</dt><dd>${fmt.int(x.windows)} cửa sổ · ${fmt.int(x.positives)} ca (${fmt.pct(x.rate)})</dd>`).join("")}
        <dt>Năm huấn luyện / kiểm định</dt><dd>≤ ${cfg.train_end} / ${cfg.train_end + 1}–${cfg.valid_end}</dd>
        <dt>Ngưỡng cảnh báo</dt><dd>${fmt.pct(m.threshold)} (báo động giả ${fmt.pct(cfg.alarm_fpr, 0)} trên kiểm định)</dd>
        <dt>Khoảng tin cậy</dt><dd>${cfg.n_boot} lần bootstrap theo doanh nghiệp</dd>
      </dl>
    </div>
  </div>

  <div class="callout info">${ICON.info}<div><b>Cách đọc điểm rủi ro.</b> Tỉ lệ phá sản nền chỉ ${fmt.pct(m.base_rate)}, nên xác suất vài phần trăm đã là cao.
    Ngưỡng cảnh báo được đặt trên giai đoạn kiểm định để 10% doanh nghiệp bình thường bị gắn cờ; đổi lại, mô hình bắt được
    ${det[0] ? fmt.pct(det[0].detection_rate, 0) : "–"} ca phá sản từ một năm trước. Điểm số là công cụ sàng lọc để chuyên viên xem xét, không phải kết luận.</div></div>
  </div>`;
}
