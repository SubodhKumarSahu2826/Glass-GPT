// =========================================================
// app.js: Glass-GPT Studio, Compare A/B, and Branch Tree logic.
// =========================================================

import { generateStream, getHealth, getModelInfo, predictNext } from "./api.js";
import { initTheme } from "./theme.js";
import {
  $, appendTokenEvent, el, endOutput, hideTokenTooltip, renderCandidates,
  renderHistory, renderModelInfo, renderTokens, setStats, setStatus,
  showError, showTokenTooltip, startOutput, tokenFragment, updateSpeedometer,
} from "./ui.js";

const INSPECT_KEY = "glass-gpt-inspect";
const HISTORY_KEY = "glass-gpt-history";

let controller = null;
let cmpController = null;
let modelReady = false;
let lastRun = null;   // { prompt, completion, events, stats, params }

// ---------- shared helpers ----------

function readSettings() {
  const seed = $("seed").value.trim();
  return {
    prompt: $("prompt").value,
    max_new_tokens: Number($("max-tokens").value),
    temperature: Number($("temperature").value),
    top_k: Number($("top-k").value),
    top_p: Number($("top-p").value),
    repetition_penalty: Number($("rep-penalty").value),
    seed: seed === "" ? null : Number(seed),
    use_cache: $("use-cache").checked,
  };
}

function syncSlider(input) {
  const out = $(`${input.id}-out`);
  if (out) out.textContent = input.value;
}

function setBusy(busy) {
  $("generate-btn").hidden = busy;
  $("stop-btn").hidden = !busy;
  $("generate-btn").disabled = !modelReady;
  $("predict-btn").disabled = busy || !modelReady;
  if (modelReady) setStatus(busy ? "busy" : "ready", busy ? "Streaming…" : "Ready");
}

function setExportEnabled(enabled) {
  $("copy-btn").disabled = !enabled;
  $("export-md-btn").disabled = !enabled;
  $("export-json-btn").disabled = !enabled;
}

// ---------- history ----------

function loadHistory() {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
  } catch {
    return [];
  }
}

function saveHistoryItem(item) {
  const items = [item, ...loadHistory()].slice(0, 30);
  try { localStorage.setItem(HISTORY_KEY, JSON.stringify(items)); } catch { /* ignore */ }
}

function refreshHistoryDrawer() {
  renderHistory(loadHistory(), (item) => {
    $("prompt").value = item.prompt;
    $("max-tokens").value = item.maxTokens;
    $("temperature").value = item.temperature;
    $("top-k").value = item.topK;
    ["max-tokens", "temperature", "top-k"].forEach((id) => syncSlider($(id)));
    const target = startOutput(item.prompt);
    appendTokenEvent(target, item.completion);
    endOutput();
    lastRun = {
      prompt: item.prompt,
      completion: item.completion,
      events: [],
      stats: { new_tokens: item.tokens, tokens_per_second: item.tokPerSec, seconds: item.seconds, use_cache: item.useCache },
      params: { temperature: item.temperature, top_k: item.topK, max_new_tokens: item.maxTokens },
    };
    setStats(lastRun.stats);
    setExportEnabled(true);
    $("history-dialog").close();
    switchMode("studio");
    if (inspectOpen()) predict();
  });
}

// ---------- Studio generation ----------

async function generate() {
  if (controller || !modelReady) return;
  const params = readSettings();
  if (!params.prompt.trim()) {
    showError("Type a prompt first.");
    $("prompt").focus();
    return;
  }
  showError(null);
  setStats(null);
  updateSpeedometer(0);
  setExportEnabled(false);
  controller = new AbortController();
  setBusy(true);

  const target = startOutput(params.prompt);
  let completion = "";
  const events = [];
  const t0 = performance.now();

  try {
    const done = await generateStream(params, {
      signal: controller.signal,
      onToken: (ev) => {
        completion += ev.text;
        events.push(ev);
        appendTokenEvent(target, ev, showTokenTooltip, hideTokenTooltip);
        const elapsed = Math.max(0.05, (performance.now() - t0) / 1000);
        updateSpeedometer(events.length / elapsed);
      },
    });
    if (done) {
      setStats(done);
      updateSpeedometer(done.tokens_per_second);
      lastRun = { prompt: params.prompt, completion, events, stats: done, params };
      setExportEnabled(true);
      saveHistoryItem({
        prompt: params.prompt,
        completion,
        tokens: done.new_tokens,
        seconds: done.seconds,
        tokPerSec: done.tokens_per_second,
        temperature: params.temperature,
        topK: params.top_k,
        maxTokens: params.max_new_tokens,
        useCache: params.use_cache,
        time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      });
    }
  } catch (err) {
    if (err.name !== "AbortError") showError(err.message);
  } finally {
    controller = null;
    endOutput();
    hideTokenTooltip();
    setBusy(false);
  }
}

function stop() {
  controller?.abort();
}

// ---------- Export & Copy ----------

function downloadFile(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

// ---------- Look inside ----------

async function predict() {
  const prompt = $("prompt").value;
  if (!prompt.trim() || !modelReady) return;
  $("predict-btn").disabled = true;
  try {
    const { tokens, candidates } = await predictNext(prompt, 10);
    renderTokens(tokens);
    renderCandidates(candidates, (word) => {
      $("prompt").value += word;
      predict();
    });
  } catch (err) {
    showError(err.message);
  } finally {
    $("predict-btn").disabled = !!controller;
  }
}

function inspectOpen() {
  return !$("inspect").classList.contains("is-collapsed");
}
function setInspectOpen(open) {
  $("inspect").classList.toggle("is-collapsed", !open);
  const toggle = $("inspect-toggle");
  toggle.setAttribute("aria-expanded", String(open));
  toggle.title = open ? "Hide Look inside" : "Show Look inside";
  try { localStorage.setItem(INSPECT_KEY, open ? "open" : "closed"); } catch { /* ignore */ }
  if (open) predict();
}
function restoreInspect() {
  let saved = null;
  try { saved = localStorage.getItem(INSPECT_KEY); } catch { /* ignore */ }
  if (saved === "closed") {
    $("inspect").classList.add("is-collapsed");
    $("inspect-toggle").setAttribute("aria-expanded", "false");
    $("inspect-toggle").title = "Show Look inside";
  }
}

// ---------- Mode Tabs ----------

function switchMode(mode) {
  for (const tab of document.querySelectorAll(".mode-tab")) {
    const active = tab.dataset.mode === mode;
    tab.classList.toggle("is-active", active);
    tab.setAttribute("aria-selected", String(active));
  }
  $("view-studio").hidden = mode !== "studio";
  $("view-compare").hidden = mode !== "compare";
  $("view-tree").hidden = mode !== "tree";
}

// ---------- Compare A vs B ----------

async function runSingleCompare(label, params, outEl, statsId, badgeEl, signal) {
  badgeEl.textContent = "Streaming…";
  const target = startOutput(params.prompt, outEl);
  let count = 0;
  const t0 = performance.now();
  const done = await generateStream(params, {
    signal,
    onToken: (ev) => {
      count += 1;
      appendTokenEvent(target, ev, showTokenTooltip, hideTokenTooltip);
      const elapsed = Math.max(0.05, (performance.now() - t0) / 1000);
      badgeEl.textContent = `${(count / elapsed).toFixed(1)} tok/s`;
    },
  });
  endOutput(outEl);
  if (done) {
    setStats(done, statsId);
    badgeEl.textContent = `${done.tokens_per_second} tok/s`;
  }
}

async function runComparison() {
  if (cmpController || !modelReady) return;
  const prompt = $("cmp-prompt").value;
  if (!prompt.trim()) {
    showError("Enter a comparison prompt first.", "cmp-error");
    return;
  }
  showError(null, "cmp-error");
  setStats(null, "cmp-a-stats");
  setStats(null, "cmp-b-stats");
  cmpController = new AbortController();
  $("cmp-run-btn").hidden = true;
  $("cmp-stop-btn").hidden = false;
  setStatus("busy", "Comparing A/B…");

  const paramsA = {
    prompt,
    max_new_tokens: Number($("cmp-a-len").value),
    temperature: Number($("cmp-a-temp").value),
    top_k: Number($("cmp-a-topk").value),
    seed: 42,
    use_cache: $("cmp-a-cache").checked,
  };
  const paramsB = {
    prompt,
    max_new_tokens: Number($("cmp-b-len").value),
    temperature: Number($("cmp-b-temp").value),
    top_k: Number($("cmp-b-topk").value),
    seed: 42,
    use_cache: $("cmp-b-cache").checked,
  };

  try {
    await runSingleCompare("A", paramsA, $("cmp-a-out"), "cmp-a-stats", $("cmp-a-badge"), cmpController.signal);
    await runSingleCompare("B", paramsB, $("cmp-b-out"), "cmp-b-stats", $("cmp-b-badge"), cmpController.signal);
  } catch (err) {
    if (err.name !== "AbortError") showError(err.message, "cmp-error");
  } finally {
    cmpController = null;
    endOutput($("cmp-a-out"));
    endOutput($("cmp-b-out"));
    $("cmp-run-btn").hidden = false;
    $("cmp-stop-btn").hidden = true;
    setStatus("ready", "Ready");
  }
}

// ---------- Interactive Branch Tree ----------

let treeRoot = "";
let treeLevels = []; // [{ chosenIndex, candidates: [{id, text, probability}] }]

function activeTreePath() {
  return treeRoot + treeLevels.map((lvl) => (lvl.chosenIndex >= 0 ? lvl.candidates[lvl.chosenIndex].text : "")).join("");
}

function renderTree() {
  const pathText = activeTreePath();
  $("tree-path-text").textContent = pathText || "Enter a prompt to begin.";
  $("tree-send-btn").disabled = !treeRoot;
  $("tree-copy-btn").disabled = !treeRoot;

  const container = $("tree-levels");
  container.replaceChildren(
    ...treeLevels.map((lvl, depth) => {
      const col = el("div", "tree-col glass-card");
      const head = el("div", "tree-col-head");
      head.append(el("span", "", `Step +${depth + 1}`), el("span", "", "Top 5"));
      col.append(head);

      lvl.candidates.forEach((cand, idx) => {
        const btn = el("button", "tree-node" + (lvl.chosenIndex === idx ? " is-selected" : ""));
        btn.type = "button";
        const top = el("div", "tree-node-top");
        const w = el("span");
        w.append(tokenFragment(cand.text));
        top.append(w, el("span", "", `${(cand.probability * 100).toFixed(1)}%`));
        const bar = el("span", "tree-node-bar");
        const fill = el("span", "tree-node-fill");
        fill.style.width = `${Math.max(4, cand.probability * 100)}%`;
        bar.append(fill);
        btn.append(top, bar);
        btn.addEventListener("click", () => expandBranch(depth, idx));
        col.append(btn);
      });
      return col;
    }),
  );
  container.scrollLeft = container.scrollWidth;
}

async function startBranchTree() {
  const prompt = $("tree-prompt").value;
  if (!prompt.trim() || !modelReady) return;
  showError(null, "tree-error");
  treeRoot = prompt;
  treeLevels = [];
  $("tree-start-btn").disabled = true;
  try {
    const res = await predictNext(treeRoot, 5);
    treeLevels.push({ chosenIndex: -1, candidates: res.candidates });
    renderTree();
  } catch (err) {
    showError(err.message, "tree-error");
  } finally {
    $("tree-start-btn").disabled = false;
  }
}

async function expandBranch(depth, candidateIdx) {
  if (!modelReady) return;
  showError(null, "tree-error");
  treeLevels = treeLevels.slice(0, depth + 1);
  treeLevels[depth].chosenIndex = candidateIdx;
  renderTree();

  const path = activeTreePath();
  try {
    const res = await predictNext(path, 5);
    treeLevels.push({ chosenIndex: -1, candidates: res.candidates });
    renderTree();
  } catch (err) {
    showError(err.message, "tree-error");
  }
}

// ---------- Wiring ----------

function bindControls() {
  for (const id of ["max-tokens", "temperature", "top-k", "top-p", "rep-penalty", "cmp-a-temp", "cmp-a-topk", "cmp-a-len", "cmp-b-temp", "cmp-b-topk", "cmp-b-len"]) {
    const input = $(id);
    if (!input) continue;
    syncSlider(input);
    input.addEventListener("input", () => syncSlider(input));
  }

  // Mode tabs
  for (const tab of document.querySelectorAll(".mode-tab")) {
    tab.addEventListener("click", () => switchMode(tab.dataset.mode));
  }

  // Prompt presets
  for (const btn of document.querySelectorAll("#prompt-presets .chip")) {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#prompt-presets .chip").forEach((c) => c.classList.remove("is-active"));
      btn.classList.add("is-active");
      $("prompt").value = btn.dataset.prompt;
      $("cmp-prompt").value = btn.dataset.prompt;
      $("tree-prompt").value = btn.dataset.prompt;
      if (inspectOpen()) predict();
    });
  }

  // Sampling mode presets
  for (const btn of document.querySelectorAll(".sampling-presets .chip")) {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".sampling-presets .chip").forEach((c) => c.classList.remove("is-active"));
      btn.classList.add("is-active");
      $("temperature").value = btn.dataset.temp;
      $("top-k").value = btn.dataset.topk;
      $("top-p").value = btn.dataset.topp;
      $("rep-penalty").value = btn.dataset.rep;
      ["temperature", "top-k", "top-p", "rep-penalty"].forEach((id) => syncSlider($(id)));
    });
  }

  // KV Cache note
  $("use-cache").addEventListener("change", (e) => {
    $("kv-mode-note").textContent = e.target.checked ? "O(n) fast step" : "O(n²) full recompute";
  });

  // Confidence View toggle
  $("conf-toggle").addEventListener("change", (e) => {
    $("output").classList.toggle("is-conf", e.target.checked);
    $("conf-legend").hidden = !e.target.checked;
  });

  // Studio actions
  $("generate-btn").addEventListener("click", generate);
  $("stop-btn").addEventListener("click", stop);
  $("predict-btn").addEventListener("click", predict);
  $("clear-btn").addEventListener("click", () => {
    $("output").replaceChildren(el("p", "placeholder", "Generated text will appear here."));
    setStats(null);
    updateSpeedometer(0);
    lastRun = null;
    setExportEnabled(false);
  });

  $("copy-btn").addEventListener("click", async () => {
    if (!lastRun) return;
    await navigator.clipboard.writeText(`${lastRun.prompt}${lastRun.completion}`);
    const prev = $("copy-btn").textContent;
    $("copy-btn").textContent = "Copied!";
    setTimeout(() => { $("copy-btn").textContent = prev; }, 1200);
  });
  $("export-md-btn").addEventListener("click", () => {
    if (!lastRun) return;
    const md = `# Glass-GPT Generation\n\n**Prompt:**\n\n${lastRun.prompt}\n\n**Completion:**\n\n${lastRun.completion}\n\n---\n- Tokens: ${lastRun.stats.new_tokens}\n- Speed: ${lastRun.stats.tokens_per_second} tok/s\n- Temperature: ${lastRun.params.temperature}\n- Top-k: ${lastRun.params.top_k}\n- KV Cache: ${lastRun.params.use_cache}\n`;
    downloadFile("glass-gpt-output.md", md, "text/markdown");
  });
  $("export-json-btn").addEventListener("click", () => {
    if (!lastRun) return;
    downloadFile("glass-gpt-output.json", JSON.stringify(lastRun, null, 2), "application/json");
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) generate();
  });

  $("inspect-toggle").addEventListener("click", () => setInspectOpen(!inspectOpen()));

  // Compare & Tree buttons
  $("cmp-run-btn").addEventListener("click", runComparison);
  $("cmp-stop-btn").addEventListener("click", () => cmpController?.abort());
  $("tree-start-btn").addEventListener("click", startBranchTree);
  $("tree-prompt").addEventListener("keydown", (e) => { if (e.key === "Enter") startBranchTree(); });
  $("tree-copy-btn").addEventListener("click", async () => {
    await navigator.clipboard.writeText(activeTreePath());
    $("tree-copy-btn").textContent = "Copied!";
    setTimeout(() => { $("tree-copy-btn").textContent = "Copy Path"; }, 1200);
  });
  $("tree-send-btn").addEventListener("click", () => {
    $("prompt").value = activeTreePath();
    switchMode("studio");
    if (inspectOpen()) predict();
  });

  // Model drawer
  const modelDialog = $("model-dialog");
  $("model-btn").addEventListener("click", () => {
    modelDialog.showModal();
    $("model-btn").setAttribute("aria-expanded", "true");
  });
  $("model-close").addEventListener("click", () => modelDialog.close());
  modelDialog.addEventListener("click", (e) => { if (e.target === modelDialog) modelDialog.close(); });
  modelDialog.addEventListener("close", () => $("model-btn").setAttribute("aria-expanded", "false"));

  // History drawer
  const histDialog = $("history-dialog");
  $("history-btn").addEventListener("click", () => {
    refreshHistoryDrawer();
    histDialog.showModal();
  });
  $("history-close").addEventListener("click", () => histDialog.close());
  $("history-clear-btn").addEventListener("click", () => {
    localStorage.removeItem(HISTORY_KEY);
    refreshHistoryDrawer();
  });
  histDialog.addEventListener("click", (e) => { if (e.target === histDialog) histDialog.close(); });
}

// ---------- startup ----------

async function waitForModel() {
  setBusy(false);
  setStatus("loading", "Loading model");
  for (;;) {
    try {
      const { model_loaded } = await getHealth();
      if (model_loaded) break;
      setStatus("loading", "Loading model");
    } catch {
      setStatus("error", "Backend offline. Run: python run.py");
    }
    await new Promise((r) => setTimeout(r, 1500));
  }
  modelReady = true;
  setBusy(false);
  try { renderModelInfo(await getModelInfo()); } catch { /* ignore */ }
  if (inspectOpen()) predict();
}

initTheme($("theme-btn"));
restoreInspect();
bindControls();
waitForModel();
