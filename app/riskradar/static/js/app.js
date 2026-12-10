// Hash router, theme toggle, global firm search.
import { api, cached, esc, fmt } from "./lib.js";
import overview from "./views/overview.js";
import monitor from "./views/monitor.js";
import firm from "./views/firm.js";
import patterns from "./views/patterns.js";
import score from "./views/score.js";
import model from "./views/model.js";
import labData from "./views/lab-data.js";
import labMining from "./views/lab-mining.js";
import labContrast from "./views/lab-contrast.js";
import labModels from "./views/lab-models.js";
import labExperiments from "./views/lab-experiments.js";

const routes = { overview, monitor, firm, patterns, score, model };
// research part: the Hành trình khai phá, one page per chapter
const lab = { data: labData, mining: labMining, contrast: labContrast, models: labModels, experiments: labExperiments };
const view = document.getElementById("view");

async function render() {
  const [name, ...args] = (location.hash.replace(/^#\/?/, "") || "overview").split("/");
  const isLab = name === "lab";
  const chapter = isLab && lab[args[0]] ? args.shift() : "data";
  const fn = isLab ? lab[chapter] : routes[name] || overview;
  const key = isLab ? `lab/${chapter}` : name === "firm" ? "monitor" : name;
  document.querySelectorAll("#nav a").forEach(a => a.classList.toggle("active", a.dataset.route === key));
  document.body.dataset.area = isLab ? "lab" : "app";
  view.innerHTML = `<div class="stack"><div class="skeleton" style="height:180px"></div><div class="grid g-4">${
    "<div class=\"skeleton\"></div>".repeat(4)}</div><div class="skeleton" style="height:320px"></div></div>`;
  try {
    await fn(view, args.map(decodeURIComponent));
    view.firstElementChild?.classList.add("fade-in");
  } catch (e) {
    view.innerHTML = `<div class="callout warn">Không tải được dữ liệu: ${esc(e.message)}</div>`;
    console.error(e);
  }
  window.scrollTo(0, 0);
}

document.getElementById("theme-btn").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  localStorage.setItem("theme", next);
  render();  // charts read colours at draw time
});

// global search: Enter opens the firm, "/" focuses, suggestions from the API
const box = document.getElementById("firm-search");
box.addEventListener("keydown", e => {
  if (e.key === "Enter" && box.value.trim()) { location.hash = `#/firm/${encodeURIComponent(box.value.trim())}`; box.value = ""; box.blur(); }
});
let pending;
box.addEventListener("input", () => {
  clearTimeout(pending);
  pending = setTimeout(async () => {
    const q = box.value.trim();
    if (!q) return;
    const hits = await api(`/api/firms?q=${encodeURIComponent(q)}&limit=12`).catch(() => []);
    document.getElementById("firm-suggest").innerHTML = hits.map(h => `<option value="${esc(h.firm_id)}">${esc(h.industry)}</option>`).join("");
  }, 150);
});
addEventListener("keydown", e => {
  if (e.key === "/" && document.activeElement.tagName !== "INPUT") { e.preventDefault(); box.focus(); }
});

cached("/api/model").then(m => {
  document.getElementById("model-pill").innerHTML =
    `<span class="chipico">AI</span><span>GBDT · PR-AUC <b>${fmt.num(m.test["PR-AUC"])}</b></span>`;
}).catch(() => {});

addEventListener("hashchange", render);
render();
