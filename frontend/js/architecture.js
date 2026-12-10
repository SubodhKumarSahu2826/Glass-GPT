// =========================================================
// architecture.js: Glass-GPT 8-step explorer + 12-head attention
// =========================================================

import { explainPrompt, getHealth } from "./api.js";
import { $, el, setStatus, tokenFragment } from "./ui.js";
import { initTheme } from "./theme.js";

let data = null;
let running = false;
let autoWriting = false;
let layerTimer = null;
let activeLayer = 11;    // 0..11
let activeHead = -1;     // -1 = Mean of 12 heads, 0..11 = individual head
let viewMode = "matrix"; // "matrix" | "arcs"

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function drawHeat(container, rows, labels) {
  const max = Math.max(1e-6, ...rows.flat().map(Math.abs));
  container.replaceChildren(
    ...rows.map((row, i) => {
      const line = el("div", "heat-row");
      const label = el("span", "heat-label");
      label.append(tokenFragment(labels[i]));
      const cells = el("div", "heat-cells");
      for (const v of row) {
        const cell = el("span", "cell");
        const pct = Math.round((Math.abs(v) / max) * 100);
        cell.style.background = `color-mix(in srgb, var(${v >= 0 ? "--pos" : "--neg"}) ${pct}%, transparent)`;
        cell.title = v.toFixed(4);
        cells.append(cell);
      }
      line.append(label, cells);
      return line;
    }),
  );
}

function drawBars(container, candidates, onPick) {
  const max = candidates[0]?.probability || 1;
  container.replaceChildren(
    ...candidates.map((c, i) => {
      const btn = el("button", "candidate" + (i === 0 ? " is-top" : ""));
      btn.type = "button";
      btn.title = `Append "${c.text}" and run again (token id ${c.id})`;
      const bar = el("span", "bar");
      bar.style.width = `${(c.probability / max) * 100}%`;
      const word = el("span", "word");
      word.append(tokenFragment(c.text));
      btn.append(bar, word, el("span", "pct", `${(c.probability * 100).toFixed(1)}%`));
      btn.addEventListener("click", () => onPick(c.text));
      const li = el("li");
      li.append(btn);
      return li;
    }),
  );
}

function drawTokens() {
  $("viz-tokens").replaceChildren(
    ...data.tokens.map((t) => {
      const chip = el("span", "token token--id");
      const text = el("span", "token-text");
      text.append(tokenFragment(t.text));
      chip.append(text, el("span", "token-id", String(t.id)));
      return chip;
    }),
  );
}

function getMatrix(layerIndex) {
  const layer = data.layers[layerIndex];
  if (activeHead >= 0 && layer.attention_heads?.[activeHead]) {
    return layer.attention_heads[activeHead];
  }
  return layer.attention;
}

function buildHeadBar() {
  const bar = $("head-bar");
  const pills = [[-1, "Avg (12)"]];
  for (let h = 0; h < 12; h++) pills.push([h, `H${h + 1}`]);
  bar.replaceChildren(
    ...pills.map(([idx, label]) => {
      const btn = el("button", "head-pill" + (activeHead === idx ? " is-active" : ""), label);
      btn.type = "button";
      btn.addEventListener("click", () => {
        activeHead = idx;
        buildHeadBar();
        drawAttention(activeLayer);
      });
      return btn;
    }),
  );
}

function drawAttentionMatrix(matrix) {
  const n = data.tokens.length;
  const box = $("viz-attention");
  box.style.setProperty("--n", n);
  box.style.setProperty("--cell", `${Math.max(10, Math.min(28, Math.floor(420 / n)))}px`);

  const cells = [];
  matrix.forEach((row, i) => {
    const label = el("span", "attn-label");
    label.append(tokenFragment(data.tokens[i].text));
    cells.push(label);
    row.forEach((w, j) => {
      const cell = el("span", "attn-cell");
      if (j <= i) {
        cell.style.background = `color-mix(in srgb, var(--accent) ${Math.round(Math.sqrt(w) * 100)}%, transparent)`;
        cell.title = `"${data.tokens[i].text}" → "${data.tokens[j].text}": ${(w * 100).toFixed(1)}%`;
      } else {
        cell.classList.add("is-masked");
        cell.title = "masked: causal attention hides future tokens";
      }
      cells.push(cell);
    });
  });
  box.replaceChildren(...cells);
}

function drawAttentionArcs(matrix) {
  const svg = $("attn-arcs-svg");
  const n = data.tokens.length;
  const width = Math.max(540, n * 68);
  const height = 220;
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.replaceChildren();

  const NS = "http://www.w3.org/2000/svg";
  const stepX = width / (n + 1);
  const baseY = 186;
  const focusRow = n - 1; // last token by default

  const renderArcsFor = (queryIdx) => {
    svg.replaceChildren();
    const row = matrix[queryIdx];
    row.forEach((w, j) => {
      if (j > queryIdx || w < 0.02) return;
      const x1 = stepX * (queryIdx + 1);
      const x2 = stepX * (j + 1);
      const midX = (x1 + x2) / 2;
      const dist = Math.abs(x1 - x2);
      const arcTop = Math.max(24, baseY - Math.max(28, dist * 0.55));
      const path = document.createElementNS(NS, "path");
      path.setAttribute("class", "attn-arc-line");
      path.setAttribute(
        "d",
        j === queryIdx
          ? `M ${x1} ${baseY - 12} C ${x1 - 18} ${baseY - 56}, ${x1 + 18} ${baseY - 56}, ${x1} ${baseY - 12}`
          : `M ${x1} ${baseY - 12} Q ${midX} ${arcTop}, ${x2} ${baseY - 12}`,
      );
      path.setAttribute("stroke-width", String(Math.max(1.2, w * 9)));
      path.setAttribute("stroke-opacity", String(Math.min(0.95, Math.max(0.18, Math.sqrt(w)))));
      const title = document.createElementNS(NS, "title");
      title.textContent = `"${data.tokens[queryIdx].text}" → "${data.tokens[j].text}": ${(w * 100).toFixed(1)}%`;
      path.append(title);
      svg.append(path);
    });

    data.tokens.forEach((tok, idx) => {
      const text = document.createElementNS(NS, "text");
      text.setAttribute("x", String(stepX * (idx + 1)));
      text.setAttribute("y", String(baseY + 12));
      text.setAttribute("class", "attn-arc-tok" + (idx === queryIdx ? " is-focus" : ""));
      text.textContent = tok.text.replace(/ /g, "·").replace(/\n/g, "↵");
      text.addEventListener("mouseenter", () => renderArcsFor(idx));
      svg.append(text);
    });
  };

  renderArcsFor(focusRow);
}

function drawAttention(layerIndex) {
  activeLayer = layerIndex;
  const matrix = getMatrix(layerIndex);
  $("layer-out").textContent = layerIndex + 1;
  $("layer-range").value = layerIndex + 1;
  $("head-label").textContent = activeHead === -1 ? "Mean of 12 heads" : `Head ${activeHead + 1} of 12`;

  $("viz-attention").hidden = viewMode !== "matrix";
  $("viz-attention-arcs").hidden = viewMode !== "arcs";

  if (viewMode === "matrix") drawAttentionMatrix(matrix);
  else drawAttentionArcs(matrix);
}

function drawLens() {
  const final = data.prediction[0].id;
  $("viz-lens").replaceChildren(
    ...data.layers.map((layer, i) => {
      const guess = layer.top[0];
      const li = el("li", "lens-row" + (guess.id === final ? " is-final" : ""));
      li.style.animationDelay = `${i * 60}ms`;
      const word = el("span", "lens-word");
      word.append(tokenFragment(guess.text));
      const track = el("span", "lens-track");
      const fill = el("span", "lens-fill");
      fill.style.width = `${Math.max(2, guess.probability * 100)}%`;
      track.append(fill);
      li.append(el("span", "lens-layer", `Block ${i + 1}`), word, track,
        el("span", "lens-pct", `${(guess.probability * 100).toFixed(1)}%`));
      li.title = layer.top.map((t) => `${t.text.trim() || "␣"} ${(t.probability * 100).toFixed(1)}%`).join("  ·  ");
      return li;
    }),
  );
}

function drawAll() {
  const labels = data.tokens.map((t) => t.text);
  const positions = data.tokens.map((_, i) => `pos ${i}`);
  document.querySelector("[data-dims]").textContent = `Showing the first ${data.dims_shown} of 768.`;

  drawTokens();
  drawHeat($("viz-tok-emb"), data.token_embedding, labels);
  drawHeat($("viz-pos-emb"), data.position_embedding, positions);
  drawHeat($("viz-sum-emb"), data.combined_embedding, labels);
  buildHeadBar();
  drawAttention(activeLayer);
  drawLens();
  drawHeat($("viz-final"), [data.final_hidden], [data.tokens.at(-1).text]);

  const [lo, hi] = data.logit_range;
  $("viz-logits").textContent =
    `768 numbers  →  50,257 scores   (lowest ${lo}, highest ${hi})`;

  drawBars($("viz-probs"), data.prediction, appendAndRun);
}

async function reveal(delay) {
  const steps = [...document.querySelectorAll(".step")];
  const chips = [...document.querySelectorAll("#pipeline li")];
  steps.forEach((s) => s.classList.remove("is-visible"));
  chips.forEach((c) => c.classList.remove("is-current", "is-done"));

  for (let i = 0; i < steps.length; i++) {
    chips[i - 1]?.classList.replace("is-current", "is-done");
    chips[i].classList.add("is-current");
    steps[i].classList.add("is-visible");
    await sleep(delay);
  }
  chips.at(-1).classList.replace("is-current", "is-done");
}

function showError(message) {
  $("arch-error").textContent = message ?? "";
  $("arch-error").hidden = !message;
}

function setButtons() {
  $("run-btn").disabled = running || autoWriting;
  $("step-btn").disabled = running || autoWriting || !data;
  $("auto-btn").disabled = (running && !autoWriting) || !data;
  $("auto-btn").textContent = autoWriting ? "Stop" : "Auto-write 10";
}

async function run({ delay = 140 } = {}) {
  const prompt = $("arch-prompt").value;
  if (!prompt.trim() || running) return false;
  running = true;
  setButtons();
  setStatus("busy", "Tracing…");
  showError(null);
  try {
    data = await explainPrompt(prompt, 10);
    drawAll();
    await reveal(delay);
    return true;
  } catch (err) {
    showError(err.message);
    return false;
  } finally {
    running = false;
    setStatus("ready", "Ready");
    setButtons();
  }
}

function appendAndRun(text) {
  $("arch-prompt").value += text;
  run();
}

async function autoWrite() {
  if (autoWriting) { autoWriting = false; setButtons(); return; }
  autoWriting = true;
  setButtons();
  for (let i = 0; i < 10 && autoWriting; i++) {
    $("arch-prompt").value += data.prediction[0].text;
    if (!(await run({ delay: 35 }))) break;
    await sleep(240);
  }
  autoWriting = false;
  setButtons();
}

function playLayers() {
  clearInterval(layerTimer);
  let i = 0;
  drawAttention(0);
  layerTimer = setInterval(() => {
    i += 1;
    if (i >= data.layers.length) return clearInterval(layerTimer);
    drawAttention(i);
  }, 450);
}

async function waitForModel() {
  setStatus("loading", "Loading model");
  for (;;) {
    try {
      if ((await getHealth()).model_loaded) break;
    } catch {
      setStatus("error", "Backend offline. Run: python run.py");
    }
    await sleep(1500);
  }
  setStatus("ready", "Ready");
  run();
}

initTheme($("theme-btn"));
$("run-btn").addEventListener("click", () => run());
$("arch-prompt").addEventListener("keydown", (e) => { if (e.key === "Enter") run(); });
$("step-btn").addEventListener("click", () => appendAndRun(data.prediction[0].text));
$("auto-btn").addEventListener("click", autoWrite);
$("layer-range").addEventListener("input", (e) => {
  clearInterval(layerTimer);
  if (data) drawAttention(Number(e.target.value) - 1);
});
$("play-layers").addEventListener("click", () => { if (data) playLayers(); });
$("attn-view-btn").addEventListener("click", () => {
  viewMode = viewMode === "matrix" ? "arcs" : "matrix";
  $("attn-view-btn").textContent = viewMode === "matrix" ? "Arcs View" : "Matrix View";
  if (data) drawAttention(activeLayer);
});
waitForModel();
