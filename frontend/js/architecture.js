// =========================================================
// architecture.js: Glass-GPT 3D Forward Pass + 8-step explorer
// =========================================================

import { explainPrompt, getHealth } from "./api.js";
import { $, el, setStatus, tokenFragment } from "./ui.js";
import { initTheme } from "./theme.js";

let data = null;
let running = false;
let autoWriting = false;
let layerTimer = null;
let tracing3d = false;
let activeLayer = 11;    // 0..11 (for Step 5 attention)
let selectedStage = 12;  // 0=Embeddings, 1..12=Block 1..12, 13=ln_f, 14=LM Head
let activeHead = -1;     // -1 = Mean of 12 heads, 0..11 = individual head
let viewMode = "matrix"; // "matrix" | "arcs"

// 3D Camera state
let camRx = -10;
let camRy = -22;
let orbiting = false;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------- small drawing helpers ----------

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
      btn.title = onPick ? `Append "${c.text}" and run again (token id ${c.id})` : `token id ${c.id}`;
      const bar = el("span", "bar");
      bar.style.width = `${(c.probability / max) * 100}%`;
      const word = el("span", "word");
      word.append(tokenFragment(c.text));
      btn.append(bar, word, el("span", "pct", `${(c.probability * 100).toFixed(1)}%`));
      if (onPick) btn.addEventListener("click", () => onPick(c.text));
      const li = el("li");
      li.append(btn);
      return li;
    }),
  );
}

// ---------- 3D Interactive Transformer Stack ----------

function stageY(idx) {
  // idx 0 (Embeddings at bottom) .. 14 (LM Head at top)
  return (7 - idx) * 28;
}

function renderMetrics(rows) {
  const dl = $("hud-metrics");
  dl.replaceChildren(
    ...rows.map(([k, v]) => {
      const wrap = document.createElement("div");
      wrap.append(el("dt", "", k), el("dd", "", String(v)));
      return wrap;
    }),
  );
}

function updateHud(stageIdx) {
  if (!data) return;
  selectedStage = stageIdx;
  const T = data.tokens.length;
  const lastTok = data.tokens.at(-1)?.text ?? "";

  $("hud-prev-btn").disabled = stageIdx <= 0;
  $("hud-next-btn").disabled = stageIdx >= 14;

  // Highlight active slab in 3D stack
  for (const slab of document.querySelectorAll(".stack3d-slab")) {
    slab.classList.toggle("is-selected", Number(slab.dataset.stage) === stageIdx);
  }

  if (stageIdx === 0) {
    $("hud-stage-badge").textContent = "Input Stage";
    $("hud-title").textContent = "Token + Position Embeddings";
    $("hud-desc").textContent = "Each token ID looks up a 768-dim meaning vector (wte) and adds a learned position vector (wpe).";
    $("hud-circuit").hidden = true;
    renderMetrics([
      ["Tensor shape", `(1, ${T}, 768)`],
      ["Tables", "50,257×768 + 1,024×768"],
      ["Last token", JSON.stringify(lastTok)],
    ]);
    $("hud-top-list").replaceChildren(el("li", "muted small", "Logit lens begins after Block 1."));
    return;
  }

  if (stageIdx >= 1 && stageIdx <= 12) {
    const li = stageIdx - 1;
    const layer = data.layers[li];
    const lastNorm = layer.hidden_norm.at(-1);
    const lastAttnRow = layer.attention.at(-1);
    let bestJ = 0;
    lastAttnRow.forEach((w, j) => { if (w > lastAttnRow[bestJ]) bestJ = j; });
    const attendedTok = data.tokens[bestJ]?.text ?? "";
    const attendedPct = `${(lastAttnRow[bestJ] * 100).toFixed(1)}%`;

    $("hud-stage-badge").textContent = `Block ${stageIdx} / 12`;
    $("hud-title").textContent = `Transformer Block ${stageIdx}`;
    $("hud-desc").textContent = "Last token gathers context across 12 causal heads, transforms via GELU MLP, and adds back to the residual stream.";
    $("hud-circuit").hidden = false;
    renderMetrics([
      ["Residual shape", `(1, ${T}, 768)`],
      ["Last-token norm", lastNorm.toFixed(1)],
      ["Top attended", `${JSON.stringify(attendedTok)} (${attendedPct})`],
    ]);
    drawBars($("hud-top-list"), layer.top, null);

    // Sync Step 5 Attention & Logit Lens
    drawAttention(li);
    return;
  }

  if (stageIdx === 13) {
    $("hud-stage-badge").textContent = "Final Norm";
    $("hud-title").textContent = "Final LayerNorm (ln_f)";
    $("hud-desc").textContent = "Normalizes the residual stream across all 768 dimensions before projecting into vocabulary space.";
    $("hud-circuit").hidden = true;
    renderMetrics([
      ["Vector shape", "(768,)"],
      ["Last-token norm", data.layers.at(-1).hidden_norm.at(-1).toFixed(1)],
      ["Epsilon", "1e-5"],
    ]);
    drawBars($("hud-top-list"), data.layers.at(-1).top, null);
    return;
  }

  // stageIdx === 14: LM Head
  const [lo, hi] = data.logit_range;
  $("hud-stage-badge").textContent = "Output Head";
  $("hud-title").textContent = "LM Head → Softmax";
  $("hud-desc").textContent = "Multiplies normalized vector by tied wte weights (768 → 50,257) and converts logits to probabilities.";
  $("hud-circuit").hidden = true;
  renderMetrics([
    ["Logits shape", "(50,257,)"],
    ["Score range", `${lo} to ${hi}`],
    ["Top prediction", `${JSON.stringify(data.prediction[0].text)} (${(data.prediction[0].probability * 100).toFixed(1)}%)`],
  ]);
  drawBars($("hud-top-list"), data.prediction.slice(0, 4), appendAndRun);
}

function buildStack3D() {
  const container = $("stack3d-layers");
  const maxNorm = Math.max(1, ...data.layers.map((l) => l.hidden_norm.at(-1)));
  const slabs = [];

  const makeSlab = (stageIdx, tag, wordText, pctNum, fillRatio, isCap = false) => {
    const btn = el("button", "stack3d-slab" + (isCap ? " stack3d-slab--cap" : ""));
    btn.type = "button";
    btn.dataset.stage = String(stageIdx);
    btn.style.setProperty("--y", `${stageY(stageIdx)}px`);

    const tagEl = el("span", "slab-tag", tag);
    const wordEl = el("span", "slab-word");
    wordEl.append(tokenFragment(wordText));
    const bar = el("span", "slab-bar");
    const fill = el("span", "slab-fill");
    fill.style.width = `${Math.max(4, Math.min(100, fillRatio * 100))}%`;
    bar.append(fill);
    const pctEl = el("span", "slab-pct", pctNum);

    btn.append(tagEl, wordEl, bar, pctEl);
    btn.addEventListener("click", () => updateHud(stageIdx));
    return btn;
  };

  // Stage 0: Embeddings
  slabs.push(makeSlab(0, "EMB", `${data.tokens.length} tokens`, "768d", 0.25, true));

  // Stages 1..12: Transformer Blocks
  data.layers.forEach((layer, i) => {
    const top = layer.top[0];
    const norm = layer.hidden_norm.at(-1);
    slabs.push(
      makeSlab(
        i + 1,
        `B${i + 1}`,
        top.text,
        `${(top.probability * 100).toFixed(0)}%`,
        norm / maxNorm,
        false,
      ),
    );
  });

  // Stage 13: Final LayerNorm
  slabs.push(makeSlab(13, "LN_F", "norm(x)", "1e-5", 0.9, true));

  // Stage 14: LM Head Output
  const winner = data.prediction[0];
  slabs.push(makeSlab(14, "HEAD", winner.text, `${(winner.probability * 100).toFixed(1)}%`, winner.probability, true));

  container.replaceChildren(...slabs);
  updateHud(selectedStage);
}

async function trace3DPass() {
  if (!data || tracing3d) return;
  tracing3d = true;
  $("trace-3d-btn").disabled = true;
  const pulse = $("stack3d-pulse");
  pulse.classList.add("is-on");

  const slabs = [...document.querySelectorAll(".stack3d-slab")];
  for (let s = 0; s <= 14; s++) {
    pulse.style.setProperty("--py", `${stageY(s)}px`);
    slabs.forEach((elSlab) => elSlab.classList.toggle("is-pulsing", Number(elSlab.dataset.stage) === s));
    updateHud(s);
    await sleep(165);
  }

  slabs.forEach((elSlab) => elSlab.classList.remove("is-pulsing"));
  pulse.classList.remove("is-on");
  updateHud(12);
  tracing3d = false;
  $("trace-3d-btn").disabled = false;
}

function applyCamera(rx, ry) {
  camRx = Math.max(-42, Math.min(42, rx));
  camRy = ry;
  const world = $("stack3d-world");
  world.style.setProperty("--rx", `${camRx.toFixed(1)}deg`);
  world.style.setProperty("--ry", `${camRy.toFixed(1)}deg`);
}

function bind3DControls() {
  const viewport = $("stack3d-viewport");
  const world = $("stack3d-world");
  let dragging = false;
  let startX = 0;
  let startY = 0;
  let baseRx = camRx;
  let baseRy = camRy;

  viewport.addEventListener("pointerdown", (e) => {
    if (e.target.closest("button")) return;
    dragging = true;
    orbiting = false;
    $("cam-orbit-btn").classList.remove("is-active");
    world.classList.remove("is-orbiting");
    world.classList.add("is-dragging");
    startX = e.clientX;
    startY = e.clientY;
    baseRx = camRx;
    baseRy = camRy;
    viewport.setPointerCapture(e.pointerId);
  });

  viewport.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const dx = e.clientX - startX;
    const dy = e.clientY - startY;
    applyCamera(baseRx - dy * 0.25, baseRy + dx * 0.35);
  });

  const endDrag = () => {
    if (!dragging) return;
    dragging = false;
    world.classList.remove("is-dragging");
  };
  viewport.addEventListener("pointerup", endDrag);
  viewport.addEventListener("pointercancel", endDrag);

  for (const btn of document.querySelectorAll("[data-cam]")) {
    btn.addEventListener("click", () => {
      orbiting = false;
      world.classList.remove("is-orbiting");
      $("cam-orbit-btn").classList.remove("is-active");
      document.querySelectorAll("[data-cam]").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      const preset = btn.dataset.cam;
      if (preset === "iso") applyCamera(-10, -22);
      else if (preset === "front") applyCamera(0, 0);
      else if (preset === "side") applyCamera(-6, -54);
    });
  }

  $("cam-orbit-btn").addEventListener("click", () => {
    orbiting = !orbiting;
    $("cam-orbit-btn").classList.toggle("is-active", orbiting);
    world.classList.toggle("is-orbiting", orbiting);
  });

  $("trace-3d-btn").addEventListener("click", trace3DPass);
  $("hud-prev-btn").addEventListener("click", () => updateHud(Math.max(0, selectedStage - 1)));
  $("hud-next-btn").addEventListener("click", () => updateHud(Math.min(14, selectedStage + 1)));
}

// ---------- Steps 1..8 ----------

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
  const focusRow = n - 1;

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

  // Highlight matching Logit Lens row
  document.querySelectorAll("#viz-lens .lens-row").forEach((row, idx) => {
    row.classList.toggle("is-active", idx === layerIndex);
  });
}

function drawLens() {
  const final = data.prediction[0].id;
  $("viz-lens").replaceChildren(
    ...data.layers.map((layer, i) => {
      const guess = layer.top[0];
      const li = el("li", "lens-row" + (guess.id === final ? " is-final" : "") + (i === activeLayer ? " is-active" : ""));
      li.style.animationDelay = `${i * 55}ms`;
      li.style.cursor = "pointer";
      const word = el("span", "lens-word");
      word.append(tokenFragment(guess.text));
      const track = el("span", "lens-track");
      const fill = el("span", "lens-fill");
      fill.style.width = `${Math.max(2, guess.probability * 100)}%`;
      track.append(fill);
      li.append(el("span", "lens-layer", `Block ${i + 1}`), word, track,
        el("span", "lens-pct", `${(guess.probability * 100).toFixed(1)}%`));
      li.title = layer.top.map((t) => `${t.text.trim() || "␣"} ${(t.probability * 100).toFixed(1)}%`).join("  ·  ");
      li.addEventListener("click", () => updateHud(i + 1));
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
  drawLens();
  drawAttention(activeLayer);
  buildStack3D();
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
  $("trace-3d-btn").disabled = running || autoWriting || !data || tracing3d;
  $("auto-btn").textContent = autoWriting ? "Stop" : "Auto-write 10";
}

async function run({ delay = 110 } = {}) {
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
    if (!(await run({ delay: 30 }))) break;
    await sleep(220);
  }
  autoWriting = false;
  setButtons();
}

function playLayers() {
  clearInterval(layerTimer);
  let i = 0;
  updateHud(1);
  layerTimer = setInterval(() => {
    i += 1;
    if (i >= data.layers.length) return clearInterval(layerTimer);
    updateHud(i + 1);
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
  await run();
  trace3DPass();
}

initTheme($("theme-btn"));
bind3DControls();
$("run-btn").addEventListener("click", async () => { if (await run()) trace3DPass(); });
$("arch-prompt").addEventListener("keydown", async (e) => { if (e.key === "Enter" && await run()) trace3DPass(); });
$("step-btn").addEventListener("click", () => appendAndRun(data.prediction[0].text));
$("auto-btn").addEventListener("click", autoWrite);
$("layer-range").addEventListener("input", (e) => {
  clearInterval(layerTimer);
  if (data) updateHud(Number(e.target.value));
});
$("play-layers").addEventListener("click", () => { if (data) playLayers(); });
$("attn-view-btn").addEventListener("click", () => {
  viewMode = viewMode === "matrix" ? "arcs" : "matrix";
  $("attn-view-btn").textContent = viewMode === "matrix" ? "Arcs View" : "Matrix View";
  if (data) drawAttention(activeLayer);
});
waitForModel();
