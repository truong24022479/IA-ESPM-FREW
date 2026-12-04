import { api, cached, chainHTML, esc, fmt, patternStory, setHeader, stratumLabel, supportCompare, table, typeLabel, typePill } from "../lib.js";

const st = { stratum: "ALL", type: "", min_gr: 2, multi_step: true, q: "", sort: "gr", offset: 0 };
const PAGE = 50;

export default async function patterns(el) {
  const [s, strata] = await Promise.all([cached("/api/summary"), cached("/api/patterns/strata")]);
  setHeader("Thư viện tín hiệu", "Chuỗi sự kiện tài chính xuất hiện ở DN sắp phá sản nhiều hơn hẳn DN bình thường");
  const types = Object.keys(strata[0]).filter(k => k !== "stratum");
  const total = r => types.reduce((a, t) => a + (r[t] || 0), 0);
  const byStratum = Object.fromEntries(strata.map(r => [r.stratum, total(r)]));

  el.innerHTML = `<div class="stack">
  <section class="hero" style="padding:26px 30px">
    <div class="grid" style="grid-template-columns:minmax(0,1fr) auto;gap:32px;align-items:center">
      <div><span class="eyebrow">Khai phá mẫu tuần tự nổi bật · ${fmt.int(s.mining.ia_patterns)} mẫu phổ biến → ${fmt.int(s.mining.n_esp_ia)} tín hiệu đạt kiểm định</span>
        <div class="hero-title" style="font-size:32px">Triệu chứng mạnh nhất là <em>chung cho mọi ngành</em></div>
        <div class="hero-sub">Mỗi tín hiệu là một chuỗi sự kiện theo thời gian, ví dụ đòn bẩy tăng rồi vốn hóa so với nợ rơi xuống nhóm thấp nhất ngành.
          Chỉ giữ chuỗi có tần suất ở DN sắp phá sản cao hơn rõ rệt (growth rate) và qua kiểm định Fisher với kiểm soát FDR.</div></div>
      <div class="grid" style="grid-template-columns:repeat(2,auto);gap:12px 28px">
        ${types.map(t => `<div class="kpi"><div class="label">${esc(typeLabel(t))}</div><div class="value" style="font-size:26px">${fmt.int(strata.reduce((a, r) => a + (r[t] || 0), 0))}</div></div>`).join("")}
      </div>
    </div>
  </section>
  <div class="row between wrap" style="gap:14px">
    <div class="seg" id="strata">${["ALL", ...s.industries].map(i => `<button data-s="${esc(i)}" class="${i === st.stratum ? "on" : ""}">${esc(stratumLabel(i))} <span class="faint">${fmt.int(byStratum[i] || 0)}</span></button>`).join("")}</div>
  </div>
  <div class="toolbar">
    <label class="field">Loại<select id="type"><option value="">Tất cả</option>${types.map(t => `<option value="${esc(t)}" ${t === st.type ? "selected" : ""}>${esc(typeLabel(t))}</option>`).join("")}</select></label>
    <label class="field"><span>Growth rate tối thiểu <b id="grv" style="color:var(--text)">×${st.min_gr}</b></span><input type="range" id="gr" min="1" max="10" step="0.5" value="${st.min_gr}" style="width:180px"></label>
    <label class="field">Sắp xếp<select id="sort">${[["gr", "Growth rate"], ["strength", "Độ mạnh CAEP"], ["supp_pos", "Tần suất ở DN phá sản"], ["q", "q-value"]].map(([v, l]) => `<option value="${v}" ${v === st.sort ? "selected" : ""}>${l}</option>`).join("")}</select></label>
    <label class="field">Chứa sự kiện<input type="search" id="q" placeholder="vd. LEV_up" value="${esc(st.q)}"></label>
    <label class="field">Độ dài<div class="seg" id="multi"><button data-m="1" class="${st.multi_step ? "on" : ""}">Nhiều bước</button><button data-m="0" class="${st.multi_step ? "" : "on"}">Tất cả</button></div></label>
  </div>
  <div class="grid g-3" id="cards"></div>
  <div class="panel flush">
    <div class="panel-head"><div><h2>Tất cả tín hiệu</h2><p class="hint" id="total"></p></div>
      <div class="row"><button class="btn" id="prev">‹ Trước</button><button class="btn" id="next">Sau ›</button></div></div>
    <div id="list"></div>
  </div></div>`;

  const load = async () => {
    const q = new URLSearchParams({ stratum: st.stratum, min_gr: st.min_gr, multi_step: st.multi_step, sort: st.sort, limit: PAGE, offset: st.offset });
    if (st.type) q.set("type", st.type);
    if (st.q) q.set("q", st.q);
    const d = await api(`/api/patterns?${q}`);
    el.querySelector("#total").textContent = `${fmt.int(d.total)} tín hiệu ở ${stratumLabel(st.stratum)} · hiển thị ${d.total ? st.offset + 1 : 0}–${st.offset + d.items.length}`;
    const top = st.offset === 0 ? d.items.slice(0, 6) : [];
    el.querySelector("#cards").innerHTML = top.length ? top.map(p => `<div class="pcard">
        <div class="top"><span class="gr" style="font-size:22px">×${fmt.num(p.gr, 1)}</span>${typePill(p.type)}</div>
        <div>${chainHTML(p.pattern)}</div>
        <div class="story">${esc(patternStory(p.pattern))}</div>
        ${supportCompare(p.supp_pos, p.supp_neg)}
        <div class="faint small">${p.count_pos} DN phá sản · q = ${fmt.sci(p.q)}</div></div>`).join("")
      : (st.offset === 0 ? `<div class="panel empty" style="grid-column:1/-1">Không có tín hiệu thỏa điều kiện</div>` : "");
    el.querySelector("#list").innerHTML = table([
      { label: "Chuỗi tín hiệu", html: r => chainHTML(r.pattern) },
      { label: "Ở DN phá sản", num: true, html: r => `<b>${fmt.pct(r.supp_pos, 0)}</b>` },
      { label: "Ở DN bình thường", num: true, html: r => fmt.pct(r.supp_neg, 1) },
      { label: "Growth rate", num: true, html: r => `<b>×${fmt.num(r.gr, 2)}</b>` },
      { label: "q (FDR)", num: true, html: r => `<span class="faint">${fmt.sci(r.q)}</span>` },
      { label: "Phạm vi", html: r => typePill(r.type) },
    ], d.items.slice(top.length));
    el.querySelector("#prev").disabled = st.offset === 0;
    el.querySelector("#next").disabled = st.offset + PAGE >= d.total;
  };
  const reset = fn => e => { fn(e); st.offset = 0; load(); };
  el.querySelectorAll("#strata button").forEach(b => b.onclick = () => {
    st.stratum = b.dataset.s; st.offset = 0;
    el.querySelectorAll("#strata button").forEach(x => x.classList.toggle("on", x === b)); load();
  });
  el.querySelectorAll("#multi button").forEach(b => b.onclick = () => {
    st.multi_step = b.dataset.m === "1"; st.offset = 0;
    el.querySelectorAll("#multi button").forEach(x => x.classList.toggle("on", x === b)); load();
  });
  el.querySelector("#type").onchange = reset(e => st.type = e.target.value);
  el.querySelector("#sort").onchange = reset(e => st.sort = e.target.value);
  el.querySelector("#gr").oninput = e => el.querySelector("#grv").textContent = `×${e.target.value}`;
  el.querySelector("#gr").onchange = reset(e => st.min_gr = +e.target.value);
  el.querySelector("#q").onchange = reset(e => st.q = e.target.value.trim());
  el.querySelector("#prev").onclick = () => { st.offset = Math.max(0, st.offset - PAGE); load(); };
  el.querySelector("#next").onclick = () => { st.offset += PAGE; load(); };
  await load();
}
