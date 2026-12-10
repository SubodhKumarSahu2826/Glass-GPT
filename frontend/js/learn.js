// =========================================================
// learn.js: the "Learn" page: 11 short lessons, each with an
// animated diagram. Lessons 2–9 use real numbers from the model
// (POST /api/explain); lessons 1 and 10 call the model live.
// =========================================================

import { explainPrompt, getHealth, getModelInfo, predictNext } from "./api.js";
import { $, el, setStatus, tokenFragment } from "./ui.js";
import { initTheme } from "./theme.js";

const EXAMPLE = "The capital of France is";   // sentence used by lessons 2–9
const CELLS = 24;                              // how many of the 768 numbers to draw
let example = null;                            // /api/explain result for EXAMPLE
let current = null;                            // name of the lesson on screen
let runId = 0;                                 // cancels an animation when the lesson changes

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
/** Sleep, but tell the caller to stop if the user moved to another lesson. */
async function wait(ms, run) { await sleep(ms); return isRunning(run); }

// Each demo has its own counter: replaying one restarts only that demo.
const demoRuns = new Map();
function startRun(name) {
  const n = (demoRuns.get(name) ?? 0) + 1;
  demoRuns.set(name, n);
  return { lesson: runId, name, n };
}
function isRunning(run) {
  return run.lesson === runId && demoRuns.get(run.name) === run.n;
}

// ---------- shared drawing helpers ----------

/** Draw numbers as coloured cells: red = positive, ink = negative. */
function drawCells(box, values, max, { animate = true } = {}) {
  box.replaceChildren(
    ...values.map((v, i) => {
      const c = el("span", "cell");
      const pct = Math.round((Math.abs(v) / max) * 100);
      c.style.background = `color-mix(in srgb, var(${v >= 0 ? "--pos" : "--neg"}) ${pct}%, transparent)`;
      c.title = v.toFixed(3);
      if (animate) c.style.animationDelay = `${i * 25}ms`;
      return c;
    }),
  );
}
const maxAbs = (...rows) => Math.max(1e-6, ...rows.flat().map(Math.abs));

function tokenChip(text, extra = "") {
  const chip = el("span", `token ${extra}`.trim());
  chip.append(tokenFragment(text));
  return chip;
}

/** Probability bars (reused by lessons 5 and 6). */
function drawBars(box, items, { highlight = 0 } = {}) {
  const max = Math.max(...items.map((x) => x.p), 1e-6);
  box.replaceChildren(
    ...items.map((x, i) => {
      const li = el("li", "pred-row" + (i === highlight ? " is-top" : "") + (x.removed ? " is-removed" : ""));
      const word = el("span", "pred-word");
      word.append(tokenFragment(x.text));
      const track = el("span", "pred-track");
      const fill = el("span", "pred-fill");
      fill.style.width = `${(x.p / max) * 100}%`;
      track.append(fill);
      li.append(word, track, el("span", "pred-pct", `${(x.p * 100).toFixed(1)}%`));
      return li;
    }),
  );
}

// =========================================================
// Lesson 1: Tokenization (live)
// =========================================================
async function playTokens() {
  const id = startRun("playTokens");
  const text = $("tok-input").value.trim() || "Hello world";
  $("tok-text").textContent = text;
  $("tok-pieces").replaceChildren();
  $("tok-ids").replaceChildren();
  let tokens;
  try {
    ({ tokens } = await predictNext(text, 1));
  } catch (err) {
    $("tok-pieces").textContent = err.message;
    return;
  }
  if (!(await wait(400, id))) return;
  for (const [i, t] of tokens.entries()) {           // pieces appear one by one
    $("tok-pieces").append(tokenChip(t.text, `pop tone-${i % 2}`));
    if (!(await wait(170, id))) return;
  }
  if (!(await wait(300, id))) return;
  for (const [i, t] of tokens.entries()) {           // then their numbers
    $("tok-ids").append(el("span", `token token-num pop tone-${i % 2}`, String(t.id)));
    if (!(await wait(120, id))) return;
  }
}

// =========================================================
// Lesson 2: Embeddings (real numbers)
// =========================================================
let embIndex = 1;

async function playEmbeddings() {
  const id = startRun("playEmbeddings");
  const tok = example.tokens[embIndex];
  $("emb-word").replaceChildren(tokenFragment(tok.text));
  $("emb-id").textContent = `id ${tok.id}`;
  document.querySelectorAll("#emb-choices button").forEach((b, i) =>
    b.classList.toggle("is-active", i === embIndex));

  // A tiny picture of the 50,257-row table; the scan stops at this token's row.
  const ids = [0, 1, 2, "…", tok.id, "…", 50256];
  const table = $("emb-table");
  table.querySelectorAll(".emb-row").forEach((r) => r.remove());
  const rows = ids.map((n) => {
    const row = el("div", "emb-row" + (n === "…" ? " is-gap" : ""));
    row.append(el("span", "emb-row-id", n === "…" ? "⋮" : `row ${n.toLocaleString()}`));
    if (n !== "…") row.append(el("span", "emb-row-bar"));
    table.append(row);
    return row;
  });
  $("emb-cells").replaceChildren();

  for (const [i, row] of rows.entries()) {
    rows.forEach((r) => r.classList.remove("is-scan"));
    row.classList.add("is-scan");
    if (!(await wait(260, id))) return;
    if (ids[i] === tok.id) { row.classList.add("is-found"); break; }
  }
  const values = example.token_embedding[embIndex].slice(0, CELLS);
  drawCells($("emb-cells"), values, maxAbs(values));
}

function setupEmbeddings() {
  $("emb-choices").replaceChildren(
    ...example.tokens.map((t, i) => {
      const b = el("button", "choice");
      b.type = "button";
      b.append(tokenFragment(t.text));
      b.addEventListener("click", () => { embIndex = i; playEmbeddings(); });
      return b;
    }),
  );
  $("emb-play").addEventListener("click", playEmbeddings);
}

// =========================================================
// Lesson 3: Word order / position (real numbers)
// =========================================================
let posIndex = 3;

async function playPosition() {
  const id = startRun("playPosition");
  document.querySelectorAll("#pos-tokens button").forEach((b, i) =>
    b.classList.toggle("is-active", i === posIndex));
  $("pos-n").textContent = posIndex;

  const word = example.token_embedding[posIndex].slice(0, CELLS);
  const pos = example.position_embedding[posIndex].slice(0, CELLS);
  const sum = example.combined_embedding[posIndex].slice(0, CELLS);
  const max = maxAbs(word, pos, sum);
  for (const box of ["pos-word", "pos-pos", "pos-sum"]) $(box).replaceChildren();

  drawCells($("pos-word"), word, max);
  if (!(await wait(700, id))) return;
  drawCells($("pos-pos"), pos, max);
  if (!(await wait(700, id))) return;
  drawCells($("pos-sum"), sum, max);
}

function setupPosition() {
  $("pos-tokens").replaceChildren(
    ...example.tokens.map((t, i) => {
      const b = el("button", "choice");
      b.type = "button";
      b.append(el("span", "choice-pos", String(i)), tokenFragment(t.text));
      b.addEventListener("click", () => { posIndex = i; playPosition(); });
      return b;
    }),
  );
}

// =========================================================
// Lesson 4: The transformer block (overview diagram)
// =========================================================
const TF_CAPTIONS = [
  "Each word arrives as a list of <b>768 numbers</b>.",
  "<b>A · Normalize:</b> the numbers are brought back to a standard size.",
  "<b>B · Attention:</b> each word looks back at earlier words and gathers what it needs.",
  "<b>D · Shortcut (+):</b> what was gathered is <i>added</i> to the original numbers.",
  "<b>A · Normalize</b> again, before the next part.",
  "<b>C · Feed-forward:</b> each word thinks about what it gathered, on its own.",
  "<b>D · Shortcut (+):</b> added again, so nothing is lost.",
  "Out come <b>768 improved numbers</b> per word, ready for the next block.",
];

async function playTransformer() {
  const id = startRun("playTransformer");
  const nodes = [...document.querySelectorAll(".tf-node")];
  const stack = [...document.querySelectorAll("#tf-stack span")];
  const svg = $("tf-svg");
  nodes.forEach((n) => n.classList.remove("is-on", "is-done"));
  stack.forEach((s) => s.classList.remove("is-on"));
  svg.classList.add("is-flowing");

  for (let i = 0; i < nodes.length; i++) {
    nodes[i - 1]?.classList.replace("is-on", "is-done");
    nodes[i].classList.add("is-on");
    $("tf-caption").innerHTML = TF_CAPTIONS[i];      // fixed text from this file, not user input
    if (!(await wait(1300, id))) return;
  }
  nodes.at(-1).classList.replace("is-on", "is-done");
  $("tf-caption").innerHTML = "…and the same happens in <b>all 12 blocks</b>, one after another.";
  for (const s of stack) {
    s.classList.add("is-on");
    if (!(await wait(160, id))) return;
  }
  svg.classList.remove("is-flowing");
}

// =========================================================
// Lesson 5: Normalize (LayerNorm)
// =========================================================
let normalized = false;

function drawNormChart() {
  const last = example.tokens.length - 1;
  const sizes = example.layers.map((l) => l.hidden_norm[last]);
  const max = Math.max(...sizes);
  const box = $("norm-chart");
  if (!box.children.length) {
    box.append(...sizes.map((s, i) => {
      const col = el("div", "norm-col");
      col.append(el("span", "norm-val"), el("span", "norm-bar"), el("span", "norm-label", `B${i + 1}`));
      return col;
    }));
  }
  [...box.children].forEach((col, i) => {
    col.querySelector(".norm-bar").style.height = normalized ? "40%" : `${(sizes[i] / max) * 100}%`;
    col.querySelector(".norm-val").textContent = normalized ? "1×" : Math.round(sizes[i]);
    col.classList.toggle("is-norm", normalized);
  });
  $("norm-toggle").textContent = normalized ? "Show before" : "Normalize them";
  $("norm-caption").textContent = normalized
    ? "After normalizing, every block gets numbers of the same standard size."
    : `The size grows from ${Math.round(sizes[0])} to ${Math.round(sizes.at(-1))}, about ${Math.round(sizes.at(-1) / sizes[0])}× bigger.`;
}

const NORM_EXAMPLE = [2, 10, 4, 8, 6];

function normStages() {
  const mean = NORM_EXAMPLE.reduce((a, b) => a + b) / NORM_EXAMPLE.length;
  const centred = NORM_EXAMPLE.map((v) => v - mean);
  const spread = Math.sqrt(centred.reduce((a, b) => a + b * b, 0) / centred.length);
  const scaled = centred.map((v) => v / spread);
  const learned = scaled.map((v) => v * 1.5 + 0.2);       // example scale 1.5, shift 0.2
  return [
    { values: NORM_EXAMPLE, caption: "Start: 5 numbers of very different sizes." },
    { values: centred, caption: `<b>Step 1: Subtract the average.</b> The average is ${mean}, so now the numbers sit around 0.` },
    { values: scaled, caption: `<b>Step 2: Divide by the spread.</b> The spread is ${spread.toFixed(2)}, so now they have a standard size (spread = 1).` },
    { values: learned, caption: "<b>Step 3: Learned scale and shift.</b> Multiply and add numbers the model learned during training (here ×1.5 and +0.2)." },
  ];
}

function drawNormStep(stage) {
  const max = 12.5;
  $("norm-steps").replaceChildren(...stage.values.map((v) => {
    const col = el("div", "nstep-col");
    const bar = el("span", "nstep-bar" + (v < 0 ? " is-neg" : ""));
    bar.style.height = `${(Math.abs(v) / max) * 50}%`;
    col.append(el("span", "nstep-val", (Math.round(v * 100) / 100).toString()), bar);
    return col;
  }));
  $("norm-step-caption").innerHTML = stage.caption;   // fixed text from this file
}

async function playNormSteps() {
  const id = startRun("playNormSteps");
  for (const stage of normStages()) {
    drawNormStep(stage);
    if (!(await wait(1800, id))) return;
  }
}

// =========================================================
// Lesson 6: Attention (query / key / value, lines, mask)
// =========================================================
function attentionRow() {
  const layer = Number($("attn-layer").value) - 1;
  const last = example.tokens.length - 1;
  return example.layers[layer].attention[last].slice(0, last + 1);
}

function buildQkvWords() {
  $("qkv-words").replaceChildren(...example.tokens.map((t, i) => {
    const col = el("div", "qkv-col");
    col.append(
      el("span", "qkv-tag qkv-key", "key"),
      tokenChip(t.text, i === example.tokens.length - 1 ? "qkv-token is-last" : "qkv-token"),
      el("span", "qkv-tag qkv-query", "query"),
    );
    const track = el("span", "qkv-track");
    track.append(el("span", "qkv-fill"));
    col.append(track, el("span", "qkv-pct", ""));
    return col;
  }));
  $("qkv-mix").replaceChildren();
}

function showQkvPercents(weights) {
  [...$("qkv-words").children].forEach((col, i) => {
    col.querySelector(".qkv-fill").style.height = `${Math.round(weights[i] * 100)}%`;
    col.querySelector(".qkv-pct").textContent = `${Math.round(weights[i] * 100)}%`;
  });
}

function showQkvMix(weights) {
  $("qkv-mix").replaceChildren(...weights.map((w, i) => {
    const seg = el("span", `qkv-seg tone-${i % 2}`);
    seg.style.flexGrow = Math.max(w, 0.001);
    seg.title = `${Math.round(w * 100)}% from "${example.tokens[i].text.trim()}"`;
    if (w > 0.07) seg.textContent = `${example.tokens[i].text.trim()} ${Math.round(w * 100)}%`;
    return seg;
  }));
}

async function playQkv() {
  const id = startRun("playQkv");
  const box = $("qkv-words");
  const cap = $("qkv-caption");
  buildQkvWords();
  const weights = attentionRow();
  const steps = [
    ["has-query", "<b>Step 1: Query.</b> The word <b>\"is\"</b> asks: <i>what information do I need?</i>"],
    ["has-keys", "<b>Step 2: Keys.</b> Every word (including \"is\") shows a label of what it contains."],
    ["has-match", "<b>Step 3: Compare.</b> The question is compared with each label. A better match gets a higher score."],
    ["has-pct", "<b>Step 4: Percentages.</b> The scores are turned into percentages that add up to 100%."],
    ["has-mix", "<b>Step 5: Values.</b> \"is\" takes that share of each word's information and mixes it into its own numbers."],
  ];
  for (const [cls, text] of steps) {
    box.classList.add(cls);
    cap.innerHTML = text;                              // fixed text from this file
    if (cls === "has-pct") showQkvPercents(weights);
    if (cls === "has-mix") showQkvMix(weights);
    if (!(await wait(2000, id))) return;
  }
}

function resetQkv() {
  $("qkv-words").className = "qkv-words";
  buildQkvWords();
}

function drawAttentionArcs() {
  const layer = Number($("attn-layer").value) - 1;
  $("attn-layer-out").textContent = layer + 1;
  const tokens = example.tokens;
  const last = tokens.length - 1;
  const weights = attentionRow();
  const svg = $("attn-svg");
  const W = Math.max(320, svg.clientWidth || 600);
  const H = 230, base = H - 46, pad = 50;
  const x = (i) => pad + (i * (W - 2 * pad)) / Math.max(1, last);
  const maxArc = base - 34;                          // arcs never go above the top of the box
  const NS = "http://www.w3.org/2000/svg";
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.replaceChildren();
  const maxW = Math.max(...weights, 1e-6);

  weights.forEach((w, j) => {
    if (j !== last) {
      const span = x(last) - x(j);
      const rise = Math.min(maxArc, 30 + span * 0.28) * 2;   // quadratic curve peaks at half the control height
      const path = document.createElementNS(NS, "path");
      path.setAttribute("d", `M${x(last)} ${base - 22} Q${(x(j) + x(last)) / 2} ${base - 22 - rise} ${x(j)} ${base - 22}`);
      path.setAttribute("class", "arc");
      path.style.strokeWidth = 1.5 + (w / maxW) * 8;
      path.style.opacity = 0.3 + 0.7 * (w / maxW);
      svg.append(path);
    }
    const label = document.createElementNS(NS, "text");
    label.setAttribute("x", x(j)); label.setAttribute("y", base);
    label.setAttribute("class", "arc-word" + (j === last ? " is-last" : ""));
    label.textContent = tokens[j].text.trim() || "␣";
    const pct = document.createElementNS(NS, "text");
    pct.setAttribute("x", x(j)); pct.setAttribute("y", base + 22);
    pct.setAttribute("class", "arc-pct");
    pct.textContent = `${Math.round(w * 100)}%`;
    svg.append(label, pct);
  });
}

async function playMask() {
  const id = startRun("playMask");
  const layer = Number($("attn-layer").value) - 1;
  const tokens = example.tokens;
  const n = tokens.length;
  const grid = $("mask-grid");
  grid.style.setProperty("--n", n);
  const cells = [el("span", "")];
  tokens.forEach((t) => { const h = el("span", "mask-head"); h.append(tokenFragment(t.text)); cells.push(h); });
  const rows = [];
  tokens.forEach((t, i) => {
    const h = el("span", "mask-row-head"); h.append(tokenFragment(t.text)); cells.push(h);
    const row = [];
    for (let j = 0; j < n; j++) {
      const c = el("span", "mask-cell");
      row.push(c); cells.push(c);
    }
    rows.push(row);
  });
  grid.replaceChildren(...cells);
  const A = example.layers[layer].attention;
  for (let i = 0; i < n; i++) {
    rows[i].forEach((c, j) => {
      if (j > i) { c.classList.add("is-masked"); c.title = "can't look ahead"; return; }
      c.style.background = `color-mix(in srgb, var(--accent) ${Math.round(Math.sqrt(A[i][j]) * 100)}%, transparent)`;
      c.textContent = `${Math.round(A[i][j] * 100)}`;
      c.title = `"${tokens[i].text.trim()}" looks at "${tokens[j].text.trim()}": ${Math.round(A[i][j] * 100)}%`;
    });
    if (!(await wait(450, id))) return;
  }
}

function onLayerChange() {
  drawAttentionArcs();
  if ($("qkv-words").classList.contains("has-pct")) {
    showQkvPercents(attentionRow());
    if ($("qkv-words").classList.contains("has-mix")) showQkvMix(attentionRow());
  }
  if ($("mask-grid").children.length) playMask();
}

// ---------- Try it: pick the word that asks (real attention) ----------
let askIndex = 4;

function drawAsk() {
  const layer = Number($("ask-layer").value) - 1;
  $("ask-layer-out").textContent = layer + 1;
  const tokens = example.tokens;
  const row = example.layers[layer].attention[askIndex];
  const asker = tokens[askIndex].text.trim();

  document.querySelectorAll("#ask-choices .choice").forEach((b, i) => b.classList.toggle("is-active", i === askIndex));

  $("ask-words").replaceChildren(...tokens.map((t, j) => {
    const col = el("div", "ask-col" + (j > askIndex ? " is-future" : "") + (j === askIndex ? " is-asker" : ""));
    if (j === askIndex) col.append(el("span", "qkv-pill qkv-pill--q ask-tag", "Query"));
    else col.append(el("span", "ask-tag ask-tag--empty", ""));
    col.append(tokenChip(t.text));
    if (j <= askIndex) {
      col.append(el("span", "qkv-pill qkv-pill--k ask-tag", "Key"));
      const track = el("span", "qkv-track");
      const fill = el("span", "qkv-fill");
      fill.style.height = `${Math.round(row[j] * 100)}%`;
      track.append(fill);
      col.append(track, el("span", "qkv-pct", `${Math.round(row[j] * 100)}%`), el("span", "qkv-pill qkv-pill--v ask-tag", "Value"));
    } else {
      col.append(el("span", "ask-hidden", "can't see"));
    }
    return col;
  }));

  const seen = row.slice(0, askIndex + 1);
  $("ask-mix").replaceChildren(...seen.map((w, j) => {
    const seg = el("span", `qkv-seg tone-${j % 2}`);
    seg.style.flexGrow = Math.max(w, 0.001);
    seg.title = `${Math.round(w * 100)}% of the Value of "${tokens[j].text.trim()}"`;
    if (w > 0.08) seg.textContent = `${tokens[j].text.trim()} ${Math.round(w * 100)}%`;
    return seg;
  }));

  const best = seen.map((w, j) => [w, j]).filter(([, j]) => j !== 0).sort((a, b) => b[0] - a[0])[0];
  $("ask-caption").textContent = askIndex === 0
    ? `"${asker}" is the first word, so it can only look at itself: 100% of its own Value.`
    : `"${asker}" compares its Query with ${askIndex + 1} Keys (${tokens.slice(0, askIndex + 1).map((t) => t.text.trim()).join(", ")}). ` +
      `Its new information is a mix of their Values. Apart from the first word, it takes the most from "${tokens[best[1]].text.trim()}" (${Math.round(best[0] * 100)}%).`;
}

/** Lesson 6.2: How attention works: lines, walkthrough, mask and the animation. */
function enterHowAttention() {
  drawAttentionArcs();             // needs the lesson visible to measure its width
  walkStep = 0;
  drawWalk();
  $("mask-grid").replaceChildren();
  resetQkv();
  playQkv();
}

function setupAsk() {
  $("ask-choices").replaceChildren(...example.tokens.map((t, i) => {
    const b = el("button", "choice");
    b.type = "button";
    b.append(tokenFragment(t.text));
    b.addEventListener("click", () => { askIndex = i; drawAsk(); });
    return b;
  }));
  $("ask-layer").addEventListener("input", drawAsk);
}

// ---------- Attention, step by step (9 steps with numbers) ----------
let walkStep = 0;

/** A bar whose segments are drawn to scale (2,304 numbers = full width). */
function sizeBar(label, segs, scale = 2304) {
  const row = el("div", "walk-bar-row");
  const bar = el("div", "walk-bar");
  for (const s of segs) {
    const seg = el("span", `walk-seg ${s.cls || ""}`, s.text ?? "");
    seg.style.flexBasis = `${(s.n / scale) * 100}%`;
    bar.append(seg);
  }
  row.append(el("span", "walk-bar-label", label), bar);
  return row;
}

function lines(...rows) {
  const box = el("div", "walk-formula");
  for (const r of rows) {
    const p = el("p");
    p.innerHTML = r;                                   // fixed text from this file
    box.append(p);
  }
  return box;
}

function headSegs(letter, cls) {
  return Array.from({ length: 12 }, (_, i) => ({ n: 64, cls, text: i === 0 ? `${letter}1` : i === 11 ? `${letter}12` : "" }));
}

const WALK = [
  {
    title: "1 · Start: one word = 768 numbers",
    text: "After <b>Normalize</b>, the word <b>\"is\"</b> is a list of <b>768 numbers</b>. Every other word has its own 768 numbers too.",
    visual: () => [sizeBar("\"is\"", [{ n: 768, cls: "seg-in", text: "768 numbers" }])],
  },
  {
    title: "2 · A layer makes 2,304 new numbers",
    text: "A <b>layer</b> is a big grid of learned numbers called <b>weights</b>. To make <b>one</b> new number, it multiplies each of the 768 inputs by its own weight, adds everything up, and adds one more learned number, the <b>bias</b>. It does this <b>2,304 times</b>, with different weights each time.",
    visual: () => [
      lines(
        "<b>one new number</b> = input<sub>1</sub>×weight<sub>1</sub> + input<sub>2</sub>×weight<sub>2</sub> + … + input<sub>768</sub>×weight<sub>768</sub> + bias",
        "<span class='muted'>Tiny example with 3 inputs:</span> inputs 0.5, −1, 2 · weights 2, 1, 0.5 · bias 0.1",
        "→ 0.5×2 + (−1)×1 + 2×0.5 + 0.1 = 1 − 1 + 1 + 0.1 = <b>1.1</b>",
        "<span class='muted'>Learned numbers needed:</span> each new number uses 768 weights + 1 bias = <b>769</b>",
        "2,304 new numbers × 769 = <b>1,771,776 parameters</b>  (the same as 768 × 2,304 + 2,304)",
      ),
      sizeBar("in", [{ n: 768, cls: "seg-in", text: "768" }]),
      sizeBar("out", [{ n: 2304, cls: "seg-out", text: "2,304 new numbers" }]),
    ],
  },
  {
    title: "3 · Cut into Query, Key and Value",
    text: "The 2,304 numbers are cut into <b>three parts of 768</b>: the <b>Query</b> (\"what am I looking for?\"), the <b>Key</b> (\"what do I contain?\") and the <b>Value</b> (\"what I'll share\"). That's why it is 2,304 = 3 × 768. It's done as one big layer because one big multiplication is faster than three small ones.",
    visual: () => [sizeBar("\"is\"", [
      { n: 768, cls: "seg-q", text: "Query 768" },
      { n: 768, cls: "seg-k", text: "Key 768" },
      { n: 768, cls: "seg-v", text: "Value 768" },
    ])],
  },
  {
    title: "4 · Split into 12 heads",
    text: "Query, Key and Value are each cut into <b>12 pieces of 64 numbers</b> (12 × 64 = 768). Piece 1 of each goes to head 1, piece 2 to head 2, and so on. The 12 heads work <b>at the same time</b>, separately, and each can learn to look for something different.",
    visual: () => [
      sizeBar("Query", headSegs("q", "seg-q"), 768),
      sizeBar("Key", headSegs("k", "seg-k"), 768),
      sizeBar("Value", headSegs("v", "seg-v"), 768),
      lines("<span class='muted'>Each small box = 64 numbers. The steps below happen inside <b>each</b> head.</span>"),
    ],
  },
  {
    title: "5 · Compare the Query with every Key",
    text: "In one head, \"is\" compares its <b>Query</b> (64 numbers) with the <b>Key</b> (64 numbers) of every word up to itself: <b>multiply the numbers in pairs and add them up</b>. A big result means a good match. Then the result is <b>divided by 8</b> (√64), so the scores don't get too big.",
    visual: () => [
      lines(
        "<span class='muted'>Tiny example with 4 numbers instead of 64:</span>",
        "Query of \"is\" = 1, 0, 2, −1 · Key of \"France\" = 2, 3, 1, 1",
        "→ 1×2 + 0×3 + 2×1 + (−1)×1 = <b>3</b>  (then ÷ 8 in Glass-GPT)",
        "\"is\" gets one score for each word: <b>The</b>, <b>capital</b>, <b>of</b>, <b>France</b>, <b>is</b> → 5 scores",
      ),
    ],
  },
  {
    title: "6 · Hide the future",
    text: "A word must <b>not</b> see words that come after it, or it could cheat when predicting. Those scores are set to <b>−∞</b> (minus infinity), which becomes <b>0%</b> in the next step. \"is\" is the last word, so it can see all 5 words; \"capital\" can only see \"The\" and itself.",
    visual: () => {
      const words = ["The", "capital", "of", "France", "is"];
      const grid = el("div", "walk-mask");
      grid.append(el("span"));
      words.forEach((w) => grid.append(el("span", "walk-mask-head", w)));
      words.forEach((w, i) => {
        grid.append(el("span", "walk-mask-head walk-mask-row", w));
        words.forEach((_, j) => grid.append(el("span", j <= i ? "walk-mask-cell" : "walk-mask-cell is-hidden", j <= i ? "✓" : "−∞")));
      });
      return [grid];
    },
  },
  {
    title: "7 · Scores → percentages (softmax)",
    text: "<b>Softmax</b> turns the scores into percentages that add up to 100%: raise <b>e</b> (≈ 2.718) to the power of each score, then divide each one by the total. A higher score gets a much bigger share.",
    visual: () => {
      const rows = [["word A", 2, 7.39, 66.5], ["word B", 1, 2.72, 24.5], ["word C", 0, 1.0, 9.0]];
      const box = el("div", "walk-softmax");
      for (const [w, s, e, p] of rows) {
        const r = el("div", "walk-sm-row");
        const track = el("span", "pred-track");
        const fill = el("span", "pred-fill");
        fill.style.width = `${p}%`;
        track.append(fill);
        r.append(el("span", "", w), el("span", "walk-sm-math", `score ${s} → e^${s} = ${e.toFixed(2)}`), track, el("span", "pred-pct", `${p}%`));
        box.append(r);
      }
      return [box, lines("total = 7.39 + 2.72 + 1.00 = 11.11 → 7.39 ÷ 11.11 = <b>66.5%</b>, 2.72 ÷ 11.11 = <b>24.5%</b>, 1.00 ÷ 11.11 = <b>9.0%</b>")];
    },
  },
  {
    title: "8 · Mix the Values",
    text: "Now \"is\" builds 64 new numbers in this head: it takes each word's <b>Value</b> (64 numbers), multiplies it by that word's percentage, and adds them all up. So it gets a lot of information from words with a high percentage, and little from the rest. Below: the real percentages in block 1 (average of the 12 heads).",
    visual: () => {
      const row = example.layers[0].attention[example.tokens.length - 1];
      const mix = el("div", "qkv-mix walk-mix");
      row.forEach((w, i) => {
        const seg = el("span", `qkv-seg tone-${i % 2}`, `${example.tokens[i].text.trim()} ${Math.round(w * 100)}%`);
        seg.style.flexGrow = w;
        mix.append(seg);
      });
      return [mix, lines(
        "new 64 numbers = " + row.map((w, i) => `${Math.round(w * 100)}% × Value(${example.tokens[i].text.trim()})`).join(" + "),
      )];
    },
  },
  {
    title: "9 · Join the 12 heads and combine",
    text: "Each head gives 64 numbers, so the 12 heads together give <b>12 × 64 = 768</b> numbers. A last layer (<b>768 → 768</b>) mixes the heads' results together. This is the <b>Attention</b> result; it goes to the <b>shortcut (+)</b> and is added to the word's original 768 numbers.",
    visual: () => [
      sizeBar("12 heads", headSegs("h", "seg-v"), 768),
      sizeBar("joined", [{ n: 768, cls: "seg-out", text: "768 numbers" }], 768),
      lines(
        "<span class='muted'>Combine layer:</span> 768 new numbers, each from 768 weights + 1 bias → 768 × 769 = <b>590,592 parameters</b>",
        "<span class='muted'>All of attention in one block:</span> 1,771,776 + 590,592 = <b>2,362,368 parameters</b>",
      ),
    ],
  },
];

function drawWalk() {
  const step = WALK[walkStep];
  $("walk-count").textContent = `Step ${walkStep + 1} of ${WALK.length}`;
  $("walk-title").textContent = step.title;
  $("walk-text").innerHTML = step.text;                // fixed text from this file
  $("walk-visual").replaceChildren(...step.visual());
  $("walk-dots").replaceChildren(...WALK.map((_, i) => {
    const d = el("button", "walk-dot" + (i === walkStep ? " is-on" : i < walkStep ? " is-done" : ""));
    d.type = "button";
    d.title = WALK[i].title;
    d.addEventListener("click", () => { walkStep = i; drawWalk(); });
    return d;
  }));
  $("walk-prev").disabled = walkStep === 0;
  $("walk-next").textContent = walkStep === WALK.length - 1 ? "Start again" : "Next →";
}

function setupWalk() {
  $("walk-prev").addEventListener("click", () => { walkStep = Math.max(0, walkStep - 1); drawWalk(); });
  $("walk-next").addEventListener("click", () => {
    walkStep = walkStep === WALK.length - 1 ? 0 : walkStep + 1;
    drawWalk();
  });
}

// =========================================================
// Lesson 7: Feed-forward + GELU
// =========================================================
async function playMlp() {
  const id = startRun("playMlp");
  const boxes = [...document.querySelectorAll(".mlp-box")];
  boxes.forEach((b) => b.classList.remove("is-on"));
  for (const b of boxes) {
    b.classList.add("is-on");
    if (!(await wait(800, id))) return;
  }
}

const gelu = (x) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)));

function drawGelu() {
  const svg = $("gelu-svg");
  const NS = "http://www.w3.org/2000/svg";
  const X = (x) => 30 + ((x + 3) / 6) * 290;          // x in [-3, 3]
  const Y = (y) => 190 - ((y + 0.5) / 3.5) * 170;     // y in [-0.5, 3]
  const line = (fn) => Array.from({ length: 121 }, (_, i) => {
    const x = -3 + i * 0.05;
    return `${i ? "L" : "M"}${X(x).toFixed(1)} ${Y(fn(x)).toFixed(1)}`;
  }).join(" ");
  const mk = (tag, attrs, text) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (text) n.textContent = text;
    return n;
  };
  const xv = Number($("gelu-x").value);
  svg.replaceChildren(
    mk("line", { x1: 30, x2: 320, y1: Y(0), y2: Y(0), class: "axis" }),
    mk("line", { x1: X(0), x2: X(0), y1: 15, y2: 195, class: "axis" }),
    mk("text", { x: 318, y: Y(0) + 16, class: "axis-label" }, "input"),
    mk("text", { x: X(0) + 6, y: 22, class: "axis-label axis-label--start" }, "output"),
    mk("path", { d: line((x) => Math.max(0, x)), class: "relu-line" }),
    mk("path", { d: line(gelu), class: "gelu-line" }),
    mk("line", { x1: X(xv), x2: X(xv), y1: Y(0), y2: Y(gelu(xv)), class: "gelu-guide" }),
    mk("circle", { cx: X(xv), cy: Y(gelu(xv)), r: 6, class: "gelu-dot" }),
  );
  $("gelu-x-out").textContent = xv.toFixed(1);
  $("gelu-y").textContent = gelu(xv).toFixed(2);
}

// =========================================================
// Lesson 8: Shortcut + stacking 12 blocks
// =========================================================
async function playShortcut() {
  const id = startRun("playShortcut");
  const old = example.layers[4].last_hidden.slice(0, CELLS);   // after block 5 = input to block 6
  const neu = example.layers[5].last_hidden.slice(0, CELLS);   // after block 6
  const change = neu.map((v, i) => v - old[i]);
  const max = maxAbs(old, change, neu);
  for (const b of ["sc-old", "sc-change", "sc-new"]) $(b).replaceChildren();
  drawCells($("sc-old"), old, max);
  if (!(await wait(800, id))) return;
  drawCells($("sc-change"), change, max);
  if (!(await wait(800, id))) return;
  drawCells($("sc-new"), neu, max);
}

async function playStack() {
  const id = startRun("playStack");
  const final = example.prediction[0].id;
  const box = $("stack-lens");
  box.replaceChildren();
  for (const [i, layer] of example.layers.entries()) {
    const g = layer.top[0];
    const li = el("li", "stack-row pop" + (g.id === final ? " is-final" : ""));
    const word = el("span", "stack-word");
    word.append(tokenFragment(g.text));
    const track = el("span", "pred-track");
    const fill = el("span", "pred-fill");
    fill.style.width = `${Math.max(2, g.probability * 100)}%`;
    track.append(fill);
    li.append(el("span", "stack-block", `Block ${i + 1}`), word, track, el("span", "pred-pct", `${(g.probability * 100).toFixed(0)}%`));
    box.append(li);
    if (!(await wait(450, id))) return;
  }
}

function setupTransformer() {
  $("tf-stack").replaceChildren(...Array.from({ length: 12 }, (_, i) => el("span", "", String(i + 1))));
  $("tf-play").addEventListener("click", playTransformer);
  $("norm-toggle").addEventListener("click", () => { normalized = !normalized; drawNormChart(); });
  $("norm-play").addEventListener("click", playNormSteps);
  $("qkv-play").addEventListener("click", () => { resetQkv(); playQkv(); });
  $("attn-layer").addEventListener("input", onLayerChange);
  $("mask-play").addEventListener("click", playMask);
  $("mlp-play").addEventListener("click", playMlp);
  $("gelu-x").addEventListener("input", drawGelu);
  $("sc-play").addEventListener("click", playShortcut);
  $("stack-play").addEventListener("click", playStack);
  addEventListener("resize", () => current === "attention" && drawAttentionArcs());
}

// =========================================================
// Lesson 9: Picking the next word (temperature)
// =========================================================
function drawPredict() {
  const t = Number($("pred-temp").value);
  const k = Number($("pred-topk").value);
  $("pred-temp-out").textContent = t.toFixed(1);
  $("pred-topk-out").textContent = k;
  const top = example.prediction.slice(0, 8);
  // 1. top-k: words outside the k best get 0%.  2. temperature: p^(1/T).  3. share 100% among the rest.
  const scaled = top.map((c, i) => (i < k ? Math.pow(c.probability, 1 / t) : 0));
  const total = scaled.reduce((a, b) => a + b, 0);
  drawBars($("pred-bars"), top.map((c, i) => ({ text: c.text, p: scaled[i] / total, removed: i >= k })));
  const winner = (scaled[0] / total) * 100;
  const tempNote = t < 0.5
    ? `Very low temperature: "${top[0].text.trim()}" gets ${winner.toFixed(0)}%, so it is almost always chosen.`
    : t > 1.4
      ? "High temperature: the chances are much more even, so less likely words get picked more often."
      : "Normal temperature: the model usually picks a top word, but sometimes another one.";
  const kNote = k === 1
    ? ` Top-k = 1: only "${top[0].text.trim()}" can be picked.`
    : k < 8 ? ` Top-k = ${k}: the ${8 - k} grey word${8 - k === 1 ? "" : "s"} can't be picked.` : "";
  $("pred-note").textContent = tempNote + kNote;
}

// =========================================================
// Lesson 10: Text generation loop (live)
// =========================================================
const GEN_START = "Once upon a time";
let genText = GEN_START;
let genCount = 0;
let genPlaying = false;

function renderGenText(newPiece) {
  const box = $("gen-text");
  box.replaceChildren(el("span", "muted", GEN_START));
  const rest = genText.slice(GEN_START.length);
  if (newPiece) {
    box.append(rest.slice(0, rest.length - newPiece.length), el("span", "is-new", newPiece));
  } else {
    box.append(rest);
  }
  $("gen-count").textContent = `${genCount} token${genCount === 1 ? "" : "s"}`;
}

async function playGeneration() {
  if (genPlaying) { genPlaying = false; $("gen-play").textContent = "Play"; return; }
  genPlaying = true;
  $("gen-play").textContent = "Pause";
  const id = startRun("playGeneration");
  const nodes = [...document.querySelectorAll("#lesson-generate .loop-node")];
  const light = (i) => nodes.forEach((n, k) => n.classList.toggle("is-on", k === i));

  while (genPlaying && genCount < 40 && isRunning(id)) {
    light(0);                                   // text so far
    if (!(await wait(450, id))) break;
    light(1);                                   // model thinks
    let candidates;
    try {
      ({ candidates } = await predictNext(genText, 5));
    } catch (err) {
      $("gen-text").textContent = err.message;
      break;
    }
    drawBars($("gen-bars"), candidates.map((c) => ({ text: c.text, p: c.probability })));
    if (!(await wait(550, id))) break;
    light(2);                                   // next token = the most likely one
    if (!(await wait(450, id))) break;
    light(3);                                   // add it
    genText += candidates[0].text;
    genCount += 1;
    renderGenText(candidates[0].text);
    if (!(await wait(450, id))) break;
  }
  light(-1);
  genPlaying = false;
  $("gen-play").textContent = "Play";
}

function resetGeneration() {
  genPlaying = false;
  runId++;
  genText = GEN_START;
  genCount = 0;
  renderGenText();
  $("gen-bars").replaceChildren();
  $("gen-play").textContent = "Play";
  document.querySelectorAll("#lesson-generate .loop-node").forEach((n) => n.classList.remove("is-on"));
}

// =========================================================
// Parameter knobs (lesson 2) and the full parameter count (lesson 8)
// =========================================================
let modelInfo = null;                           // GET /api/model
const fmt = (n) => n.toLocaleString("en-US");

function drawKnobs() {
  // A grid of little "knobs": each one stands for a learned number (parameter).
  $("param-knobs").replaceChildren(...Array.from({ length: 48 }, (_, i) => {
    const k = el("span", "knob");
    k.style.setProperty("--turn", `${(i * 137) % 300 - 150}deg`);
    k.style.animationDelay = `${(i % 12) * 60}ms`;
    return k;
  }));
}

function parameterRows() {
  const V = modelInfo.vocab_size, P = modelInfo.context_length, C = modelInfo.embedding_dim;
  const L = modelInfo.layers, F = 4 * C, Q = 3 * C;
  const block = [
    ["Normalize (A)", `${C} scale + ${C} shift`, 2 * C],
    ["Attention: make Q, K, V", `${C} × ${fmt(Q)} + ${fmt(Q)}`, C * Q + Q],
    ["Attention: combine heads", `${C} × ${C} + ${C}`, C * C + C],
    ["Normalize (A)", `${C} + ${C}`, 2 * C],
    ["Feed-forward: widen", `${C} × ${fmt(F)} + ${fmt(F)}`, C * F + F],
    ["Feed-forward: shrink", `${fmt(F)} × ${C} + ${C}`, F * C + C],
  ];
  const perBlock = block.reduce((s, r) => s + r[2], 0);
  return [
    { group: "Tables" },
    { name: "Token table", how: `${fmt(V)} rows × ${C}`, n: V * C, add: true, part: "tok" },
    { name: "Position table", how: `${fmt(P)} rows × ${C}`, n: P * C, add: true, part: "pos" },
    { group: "Inside one transformer block" },
    ...block.map(([name, how, n]) => ({ name, how, n, sub: true })),
    { name: "One block", how: "sum of the 6 lines above", n: perBlock, subtotal: true },
    { name: `All ${L} blocks`, how: `${fmt(perBlock)} × ${L}`, n: perBlock * L, add: true, part: "blocks" },
    { group: "End" },
    { name: "Final normalize", how: `${C} + ${C}`, n: 2 * C, add: true, part: "norm" },
    { name: "Output layer (scores)", how: "reuses the token table", n: 0, add: true },
  ];
}

/** Count a number up smoothly. Finishes on time even if the tab is in the background. */
function animateNumber(node, from, to, ms) {
  const start = performance.now();
  return new Promise((done) => {
    let finished = false;
    const finish = () => {
      if (finished) return;
      finished = true;
      node.textContent = fmt(to);
      done();
    };
    const step = (now) => {
      if (finished) return;
      const t = Math.min(1, (now - start) / ms);
      node.textContent = fmt(Math.round(from + (to - from) * (1 - (1 - t) ** 3)));
      t < 1 ? requestAnimationFrame(step) : finish();
    };
    requestAnimationFrame(step);
    setTimeout(finish, ms + 50);   // background tabs pause animation frames
  });
}

async function playCount() {
  const id = startRun("playCount");
  const rows = parameterRows();
  const body = $("count-table").tBodies[0];
  body.replaceChildren();
  $("count-bar").replaceChildren();
  $("count-check").textContent = "";
  $("count-total").textContent = "0";
  let total = 0;
  const parts = {};

  for (const r of rows) {
    const tr = el("tr", "pop");
    if (r.group) {
      tr.className = "count-group pop";
      const td = el("td", "", r.group);
      td.colSpan = 3;
      tr.append(td);
      body.append(tr);
      continue;
    }
    if (r.sub) tr.classList.add("is-sub");
    if (r.subtotal) tr.classList.add("is-subtotal");
    if (r.add) tr.classList.add("is-add");
    tr.append(el("td", "", r.name), el("td", "count-how", r.how), el("td", "count-n", fmt(r.n)));
    body.append(tr);
    if (r.add) {
      if (r.part) parts[r.part] = r.n;
      await animateNumber($("count-total"), total, total + r.n, 700);
      total += r.n;
    }
    if (!(await wait(r.sub ? 380 : 650, id))) return;
  }

  const labels = { tok: "Token table", pos: "Positions", blocks: "12 blocks", norm: "Final norm" };
  $("count-bar").replaceChildren(...Object.entries(parts).map(([k, n]) => {
    const seg = el("span", `count-seg count-seg--${k}`);
    seg.style.flexGrow = n;
    seg.title = `${labels[k]}: ${fmt(n)} (${((n / total) * 100).toFixed(1)}%)`;
    if (n / total > 0.05) seg.textContent = `${labels[k]} ${((n / total) * 100).toFixed(0)}%`;
    return seg;
  }));
  $("count-check").textContent = total === modelInfo.parameters
    ? `✓ Matches the real count the model reports: ${fmt(modelInfo.parameters)}.`
    : `The model reports ${fmt(modelInfo.parameters)}.`;
}


// =========================================================
// Lesson 11: How Glass-GPT learned (training)
// =========================================================
const TRAIN_CAPTIONS = [
  "<b>1 · Read text:</b> take a batch of text from the training data.",
  "<b>2 · Predict:</b> at every position, the model guesses the next token.",
  "<b>3 · Measure the mistake:</b> compare each guess with the real next token; the loss says how wrong it was.",
  "<b>4 · Nudge the knobs:</b> turn all 124,439,808 knobs a tiny bit in the direction that makes the loss smaller.",
];

async function playTrainLoop() {
  const id = startRun("playTrainLoop");
  const nodes = [...document.querySelectorAll(".train-node")];
  for (let i = 0; i < nodes.length; i++) {
    nodes.forEach((n, k) => n.classList.toggle("is-on", k === i));
    $("train-caption").innerHTML = TRAIN_CAPTIONS[i];          // fixed text from this file
    if (!(await wait(1600, id))) return;
  }
  nodes.forEach((n) => n.classList.remove("is-on"));
  $("train-caption").innerHTML = "…then <b>repeat</b> with the next batch of text, millions of times, until the loss stops going down.";
}

async function playTrainPairs() {
  const id = startRun("playTrainPairs");
  const words = ["The", " capital", " of", " France", " is", " Paris"];
  const box = $("train-pairs");
  box.replaceChildren();
  for (let i = 1; i < words.length; i++) {
    const li = el("li", "train-pair pop");
    const ctx = el("span", "train-ctx");
    words.slice(0, i).forEach((w) => ctx.append(tokenChip(w)));
    const target = el("span", "train-target");
    target.append(tokenChip(words[i], "is-target"));
    li.append(ctx, el("span", "qkv-arrow", "→ should predict"), target);
    box.append(li);
    if (!(await wait(600, id))) return;
  }
  box.append(el("li", "muted small", "One 6-word sentence = 5 tests. The real training data had billions of them."));
}

function drawLoss() {
  const p = Number($("loss-p").value) / 100;
  const loss = -Math.log(p);
  $("loss-p-out").textContent = `${Math.round(p * 100)}%`;
  $("loss-val").textContent = loss.toFixed(2);
  $("loss-fill").style.width = `${Math.min(100, (loss / -Math.log(0.01)) * 100)}%`;
  $("loss-note").textContent = p >= 0.8
    ? "Sure and right → tiny loss. Little to fix."
    : p >= 0.3
      ? "Somewhat right → medium loss."
      : "The right word got only a small chance → big loss. The knobs will be nudged a lot.";
}

// gradient descent on a simple valley: loss(x) = (x - 2)² + 0.5
const gdLoss = (x) => (x - 2) ** 2 + 0.5;
let gdX = -1.5;
let gdTrail = [];

function drawGd() {
  const svg = $("gd-svg");
  const NS = "http://www.w3.org/2000/svg";
  const X = (x) => 30 + ((x + 2) / 8) * 310;                 // knob value  -2 … 6
  const Y = (y) => 195 - (Math.min(y, 17) / 17) * 175;        // loss 0 … 17
  const mk = (tag, attrs, text) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (text) n.textContent = text;
    return n;
  };
  const curve = Array.from({ length: 81 }, (_, i) => {
    const x = -2 + i * 0.1;
    return `${i ? "L" : "M"}${X(x).toFixed(1)} ${Y(gdLoss(x)).toFixed(1)}`;
  }).join(" ");
  svg.replaceChildren(
    mk("line", { x1: 30, x2: 345, y1: 195, y2: 195, class: "axis" }),
    mk("text", { x: 345, y: 213, class: "axis-label" }, "knob value"),
    mk("text", { x: 34, y: 16, class: "axis-label axis-label--start" }, "loss"),
    mk("path", { d: curve, class: "gd-curve" }),
    mk("text", { x: X(2), y: Y(0.5) + 20, class: "axis-label gd-best" }, "best"),
    ...gdTrail.map((x) => mk("circle", { cx: X(x), cy: Y(gdLoss(x)), r: 3.5, class: "gd-trail" })),
    mk("circle", { cx: X(gdX), cy: Y(gdLoss(gdX)), r: 8, class: "gd-dot" }),
  );
  const slope = 2 * (gdX - 2);
  $("gd-caption").innerHTML =
    `Knob = <b>${gdX.toFixed(2)}</b> · loss = <b>${gdLoss(gdX).toFixed(2)}</b> · slope = <b>${slope.toFixed(2)}</b>. ` +
    (Math.abs(gdX - 2) < 0.05 ? "At the bottom: the knob is as good as it gets."
      : `Next step: knob − learning rate × slope.`);
}

function gdStep() {
  const lr = Number($("gd-lr").value);
  gdTrail.push(gdX);
  gdX = gdX - lr * 2 * (gdX - 2);
  gdX = Math.max(-2, Math.min(6, gdX));
  drawGd();
}

function gdReset() { gdX = -1.5; gdTrail = []; drawGd(); }

let dropTimer = null;
function drawDrop(training) {
  clearInterval(dropTimer);
  const box = $("drop-cells");
  if (!box.children.length) box.append(...Array.from({ length: 40 }, () => el("span", "drop-cell")));
  const cells = [...box.children];
  const shuffle = () => cells.forEach((c) => c.classList.toggle("is-off", training && Math.random() < 0.1));
  shuffle();
  $("drop-train").classList.toggle("btn--primary", training);
  $("drop-use").classList.toggle("btn--primary", !training);
  $("drop-caption").textContent = training
    ? "Training: a different ~10% are switched off each time."
    : "Using the model: dropout is off, all numbers are used.";
  if (training) dropTimer = setInterval(() => { if (current === "training") shuffle(); else clearInterval(dropTimer); }, 900);
}

function setupTraining() {
  $("train-play").addEventListener("click", playTrainLoop);
  $("train-pairs-play").addEventListener("click", playTrainPairs);
  $("loss-p").addEventListener("input", drawLoss);
  $("gd-step").addEventListener("click", gdStep);
  $("gd-reset").addEventListener("click", gdReset);
  $("gd-lr").addEventListener("change", gdReset);
  $("drop-train").addEventListener("click", () => drawDrop(true));
  $("drop-use").addEventListener("click", () => drawDrop(false));
}

function enterTraining() {
  drawLoss();
  gdReset();
  drawDrop(true);
  $("train-pairs").replaceChildren();
  playTrainLoop();
}

// =========================================================
// Lesson switching
// =========================================================
const LESSONS = {
  tokens: playTokens,
  embeddings: () => { drawKnobs(); playEmbeddings(); },
  position: playPosition,
  transformer: playTransformer,
  normalize: () => { normalized = false; drawNormChart(); drawNormStep(normStages()[0]); },
  qkv: drawAsk,                          // 6.1 Query, Key and Value
  attention: enterHowAttention,          // 6.2 How attention works
  mlp: () => { drawGelu(); playMlp(); },
  shortcut: () => { playShortcut(); $("stack-lens").replaceChildren(); },
  predict: drawPredict,
  generate: () => renderGenText(),
  training: enterTraining,
};

function show(name) {
  if (!LESSONS[name]) name = "tokens";
  if (current === "generate" && name !== "generate") resetGeneration();
  current = name;
  runId++;                                       // stop the previous lesson's animation
  document.querySelectorAll(".lesson").forEach((s) => (s.hidden = s.dataset.lesson !== name));
  document.querySelectorAll(".lesson-menu a").forEach((a) =>
    a.classList.toggle("is-active", a.dataset.lesson === name));
  if (location.hash !== `#${name}`) history.replaceState(null, "", `#${name}`);
  window.scrollTo({ top: 0 });
  LESSONS[name]();
}

function bindControls() {
  addEventListener("hashchange", () => show(location.hash.slice(1)));
  document.querySelectorAll("[data-next]").forEach((b) =>
    b.addEventListener("click", () => show(b.dataset.next)));
  $("tok-play").addEventListener("click", playTokens);
  $("tok-input").addEventListener("keydown", (e) => { if (e.key === "Enter") playTokens(); });
  $("pred-temp").addEventListener("input", drawPredict);
  $("pred-topk").addEventListener("input", drawPredict);
  $("gen-play").addEventListener("click", playGeneration);
  $("gen-reset").addEventListener("click", resetGeneration);
  $("count-play").addEventListener("click", playCount);
}

async function start() {
  initTheme($("theme-btn"));
  bindControls();
  setStatus("loading", "Loading model");
  for (;;) {
    try {
      if ((await getHealth()).model_loaded) break;
    } catch {
      setStatus("error", "Backend offline. Run: python run.py");
    }
    await sleep(1500);
  }
  example = await explainPrompt(EXAMPLE, 10);
  modelInfo = await getModelInfo();
  setupEmbeddings();
  setupPosition();
  setupTransformer();
  setupTraining();
  setupWalk();
  setupAsk();
  setStatus("ready", "Ready");
  show(location.hash.slice(1));
}

start();
