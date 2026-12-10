// =========================================================
// ui.js: safe DOM rendering helpers (textContent only, no innerHTML).
// =========================================================

export const $ = (id) => document.getElementById(id);

export function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

export function tokenFragment(text) {
  const frag = document.createDocumentFragment();
  for (const part of text.split(/([ \n\t])/)) {
    if (!part) continue;
    const symbol = { " ": "·", "\n": "↵", "\t": "⇥" }[part];
    frag.append(symbol ? el("span", "ws", symbol) : document.createTextNode(part));
  }
  return frag;
}

// ---------- status + errors ----------

export function setStatus(kind, text) {
  $("status").className = `status status--${kind}`;
  $("status-text").textContent = text;
  $("status").title = text;
}

export function showError(message, boxId = "error") {
  const box = $(boxId);
  if (!box) return;
  box.textContent = message ?? "";
  box.hidden = !message;
}

// ---------- output + confidence tokens ----------

export function startOutput(prompt, container = $("output")) {
  const generated = el("span", "generated");
  container.replaceChildren(el("span", "prompt-text", prompt), generated);
  container.classList.add("streaming");
  return generated;
}

function confClass(prob) {
  if (typeof prob !== "number") return "";
  if (prob >= 0.45) return "conf-high";
  if (prob >= 0.15) return "conf-mid";
  return "conf-low";
}

export function appendTokenEvent(target, ev, onEnter, onLeave) {
  const text = typeof ev === "string" ? ev : ev.text;
  const prob = typeof ev === "string" ? null : ev.prob;
  const span = el("span", `gen-tok ${confClass(prob)}`.trim(), text);
  if (typeof ev !== "string") {
    span.dataset.prob = String(ev.prob ?? "");
    span.dataset.id = String(ev.id ?? "");
    if (onEnter && onLeave) {
      span.addEventListener("mouseenter", (e) => onEnter(e, ev));
      span.addEventListener("mouseleave", onLeave);
    }
  }
  target.append(span);
}

export function endOutput(container = $("output")) {
  container.classList.remove("streaming");
}

export function showTokenTooltip(e, ev) {
  const tip = $("tok-tooltip");
  if (!tip) return;
  const pct = typeof ev.prob === "number" ? `${(ev.prob * 100).toFixed(1)}%` : "—";
  const head = el("div", "tok-tooltip-head", `${JSON.stringify(ev.text)} · ${pct} (id ${ev.id ?? "?"})`);
  const alts = el("div", "tok-tooltip-alts");
  if (Array.isArray(ev.alts) && ev.alts.length) {
    alts.append(el("span", "", "Top alternatives:"));
    for (const a of ev.alts) {
      alts.append(el("span", "", `  ${JSON.stringify(a.text)} → ${(a.prob * 100).toFixed(1)}%`));
    }
  }
  tip.replaceChildren(head, alts);
  tip.hidden = false;
  const x = Math.min(window.innerWidth - 305, Math.max(12, e.clientX + 12));
  const y = Math.min(window.innerHeight - 130, Math.max(12, e.clientY + 14));
  tip.style.left = `${x}px`;
  tip.style.top = `${y}px`;
}

export function hideTokenTooltip() {
  const tip = $("tok-tooltip");
  if (tip) tip.hidden = true;
}

export function updateSpeedometer(tokPerSec) {
  const val = $("speedo-val");
  const fill = $("speedo-fill");
  if (!val || !fill) return;
  val.textContent = tokPerSec.toFixed(1);
  const pct = Math.min(100, Math.max(4, (tokPerSec / 60) * 100));
  fill.style.width = `${pct}%`;
}

export function setStats(done, statsId = "stats") {
  const stats = $(statsId);
  if (!stats) return;
  stats.replaceChildren();
  if (!done) return;
  const parts = [
    [done.new_tokens, " tokens"],
    [`${done.seconds}s`, ""],
    [done.tokens_per_second, " tok/s"],
    [done.use_cache ? "KV Cache ON" : "KV Cache OFF", ""],
  ];
  parts.forEach(([value, unit], i) => {
    if (i) stats.append("  ·  ");
    stats.append(el("b", "", String(value)), unit);
  });
}

// ---------- look inside ----------

export function renderTokens(tokens) {
  const box = $("tokens");
  box.replaceChildren(
    ...tokens.map((t) => {
      const chip = el("span", "token");
      chip.append(tokenFragment(t.text));
      chip.title = `token id ${t.id}`;
      return chip;
    }),
  );
  $("token-count").textContent = `(${tokens.length})`;
}

export function renderCandidates(candidates, onPick) {
  const max = candidates[0]?.probability || 1;
  $("candidates").replaceChildren(
    ...candidates.map((c) => {
      const btn = el("button", "candidate");
      btn.type = "button";
      btn.title = `Append "${c.text}" (token id ${c.id})`;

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

// ---------- model drawer ----------

export function renderModelInfo(info) {
  const specs = [
    ["Name", info.name],
    ["Parameters", info.parameters.toLocaleString()],
    ["Layers", info.layers],
    ["Attention heads", info.heads],
    ["Embedding size", info.embedding_dim],
    ["Vocabulary", info.vocab_size.toLocaleString()],
    ["Context window", `${info.context_length} tokens`],
    ["Device", info.device.toUpperCase()],
    ["Load time", `${info.load_seconds}s`],
  ];
  const list = el("dl", "spec-list");
  for (const [k, v] of specs) {
    const row = el("div");
    row.append(el("dt", "", k), el("dd", "", String(v)));
    list.append(row);
  }

  const arch = el("p", "arch-line");
  arch.append(
    "Text → ", el("code", "", "tokens"),
    " → embeddings → ", el("code", "", `${info.layers} × transformer block (KV cached)`),
    " → layer norm → scores for ", el("code", "", info.vocab_size.toLocaleString()),
    " tokens. Architecture built from scratch in PyTorch with pretrained GPT-2 weights.",
  );

  $("model-info").replaceChildren(list, arch);
}

// ---------- history drawer ----------

export function renderHistory(items, onSelect) {
  const box = $("history-list");
  if (!box) return;
  if (!items.length) {
    box.replaceChildren(el("p", "muted small", "No saved generations yet."));
    return;
  }
  box.replaceChildren(
    ...items.map((item) => {
      const btn = el("button", "history-item");
      btn.type = "button";
      const meta = el("div", "history-meta");
      meta.append(
        el("span", "", `${item.tokens} tok · ${item.tokPerSec} tok/s · T=${item.temperature}`),
        el("span", "", item.time),
      );
      const preview = el("div", "history-preview", `${item.prompt}${item.completion}`);
      btn.append(meta, preview);
      btn.addEventListener("click", () => onSelect(item));
      return btn;
    }),
  );
}
