// =========================================================
// api.js: every HTTP call to the Glass-GPT backend lives here.
// =========================================================

const API_BASE =
  location.protocol === "file:" ? "http://127.0.0.1:8000/api" : "/api";

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) throw new Error(await errorMessage(res));
  return res.json();
}

async function errorMessage(res) {
  try {
    const body = await res.json();
    if (Array.isArray(body.detail)) {
      return body.detail.map((d) => `${d.loc.at(-1)}: ${d.msg}`).join("; ");
    }
    return body.detail ?? `HTTP ${res.status}`;
  } catch {
    return `HTTP ${res.status}`;
  }
}

/** GET /api/health → { status, model_loaded } */
export const getHealth = () => request("/health");

/** GET /api/model → { name, parameters, layers, ... } */
export const getModelInfo = () => request("/model");

/** POST /api/next-token → { tokens: [{id,text}], candidates: [{id,text,probability}] } */
export const predictNext = (prompt, k = 10) =>
  request("/next-token", { method: "POST", body: JSON.stringify({ prompt, k }) });

/** POST /api/explain → every step of one prediction including all 12 attention heads */
export const explainPrompt = (prompt, top_k = 10) =>
  request("/explain", { method: "POST", body: JSON.stringify({ prompt, top_k }) });

/**
 * POST /api/generate/stream: Server-Sent Events.
 * Calls onToken({ text, id, prob, alts }) for each piece and resolves with "done" stats.
 */
export async function generateStream(params, { onToken, signal }) {
  const res = await fetch(`${API_BASE}/generate/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
    signal,
  });
  if (!res.ok) throw new Error(await errorMessage(res));

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let done = null;

  while (true) {
    const { value, done: finished } = await reader.read();
    if (finished) break;
    buffer += decoder.decode(value, { stream: true });

    const events = buffer.split("\n\n");
    buffer = events.pop();

    for (const raw of events) {
      if (!raw.startsWith("data: ")) continue;
      const event = JSON.parse(raw.slice(6));
      if (event.type === "token") onToken(event);
      else if (event.type === "done") done = event;
      else if (event.type === "error") throw new Error(event.message);
    }
  }
  return done;
}
