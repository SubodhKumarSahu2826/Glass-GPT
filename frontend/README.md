# Glass-GPT frontend

The website for Glass-GPT: plain **HTML + CSS + JavaScript**. No framework, no npm, no build
step. The files in this folder are exactly what the browser runs.

It never touches the model directly. Everything goes through the backend's HTTP API.

> Backend and API details: [../backend/README.md](../backend/README.md)

---

## Run it

The backend serves these files, so there is nothing separate to start. From the project folder:

```bash
python run.py
```

It opens **http://127.0.0.1:8000** for you ([../HOW_TO_RUN.md](../HOW_TO_RUN.md)). After editing any file here, just refresh the browser
(Ctrl+F5 to bypass the cache). No restart needed.

---

## Folder layout

```
frontend/
├── index.html        Generate page: WHAT is on the page (structure)
├── learn.html        Learn page: the lessons
├── architecture.html Architecture page: every step of one prediction
├── img/              logo images made from ../logo.png (nav icon, favicon, full logo)
├── css/
│   └── style.css     HOW it looks (colours, spacing, dark mode, phone layout)
└── js/
    ├── app.js        WHAT HAPPENS when you click (logic, state)
    ├── api.js        TALKING to the backend (the only file that calls fetch)
    ├── ui.js         DRAWING on the Generate page, plus helpers the other pages share
    ├── learn.js      Learn page: lessons and animations
    ├── architecture.js Architecture page logic and drawing
    └── theme.js      light / dark switch for all pages
```

Each JavaScript file has one job, and they only depend in one direction:

```mermaid
flowchart LR
    H["index.html"] -- "loads" --> A["app.js<br/>logic"]
    A -- "imports" --> P["api.js<br/>network"]
    A -- "imports" --> U["ui.js<br/>drawing"]
    P -- "fetch /api/..." --> B[("backend")]
```

`api.js` and `ui.js` never import each other, so you can change how things look without
touching network code, and vice versa. They use native ES modules
(`<script type="module">`), which every modern browser supports.

---

## The page

| Area | HTML id(s) | Filled by | Data from |
|---|---|---|---|
| Nav: status dot | `status`, `status-text` | `ui.setStatus` | `GET /api/health` |
| Nav: **Model** link → side panel | `model-btn`, `model-dialog`, `model-info` | `ui.renderModelInfo` | `GET /api/model` |
| Nav: **Theme** link | `theme-btn` | `app.toggleTheme` | saved in the browser (`localStorage`) |
| Prompt | `prompt` | you | n/a |
| Settings (left of the prompt, stacked) | `max-tokens`, `temperature`, `top-k`, `seed` | you | n/a |
| Buttons | `generate-btn`, `stop-btn` | `app.setBusy` swaps them | n/a |
| Output box | `output` | `ui.startOutput` + `ui.appendToken` | `POST /api/generate/stream` |
| Stats line | `stats` | `ui.setStats` | `done` event of the stream |
| **Look inside** (folds to the side) | `inspect`, `inspect-toggle`, `inspect-body` | `app.setInspectOpen`; opening runs `app.predict` | open/closed is remembered (`localStorage`) |
| Tokens chips | `tokens`, `token-count` | `ui.renderTokens` | `POST /api/next-token` |
| Next-word bars | `candidates` | `ui.renderCandidates` | `POST /api/next-token` |
| Error line | `error` | `ui.showError` | any failed request |

---

## What each file does

### [index.html](index.html)

Only structure. A **nav** bar (name, status, Model, Theme), then two columns:

- **Left:** **Settings** (Length, Temperature, Top-k, Seed, one below another). Beside it, one
  column with the prompt, Generate/Stop, and the Output box. The Output box has the same width
  and border as the prompt box; it starts small (64 px) and grows as text is added.
- **Right:** **Look inside**, a sidebar. Click its title to fold it **sideways** into a thin
  vertical strip; click the strip to open it again. The page remembers which you chose.

The model details live in a `<dialog>` that opens on the right when you click **Model**.
Every element the JavaScript needs has an `id`. Sliders have an `<output>` next to them with
id `<slider-id>-out` that shows the current value.

### [css/style.css](css/style.css)

Design: **Spatial Glassmorphism (Apple Liquid Glass)** with **Functional Minimalism** and a
**12-column Bento Grid** layout. Uses native Apple system typography (`SF Pro` / `SF Mono`),
frosted translucent tiles (`backdrop-filter: blur(28px) saturate(180%)`) with specular top-edge
highlights, and a restrained Apple Blue (`#0071e3` light / `#0a84ff` dark) accent.

The custom vector logo sits in the floating toolbar (`img/logo.svg`, a frosted glass crystal prism),
the browser tab (`img/favicon.svg`), and the Model sheet (`img/logo.svg`).

- **Colour variables** at the top (`--bg`, `--text`, `--muted`, `--line`, …). The page follows
  your system's light/dark setting; the **Theme** link overrides it by setting
  `<html data-theme="light|dark">`.
- **Layout:** a 2-column grid (main + 320 px sidebar). When Look inside has the class
  `is-collapsed`, the sidebar column shrinks to 40 px (`.layout:has(.inspect.is-collapsed)`)
  and its title turns sideways (`writing-mode: vertical-rl`), so the main column gets the
  space. Below 900 px wide the sidebar moves under the main column and folds up/down instead;
  below 600 px the settings move under the prompt, two per row.
- **Sliders** use the browser's own slider, coloured with `accent-color`.

### [js/api.js](js/api.js): network

| Function | Request | Returns |
|---|---|---|
| `getHealth()` | `GET /api/health` | `{status, model_loaded}` |
| `getModelInfo()` | `GET /api/model` | model details |
| `predictNext(prompt, k)` | `POST /api/next-token` | `{tokens, candidates}` |
| `generateStream(params, {onToken, signal})` | `POST /api/generate/stream` | calls `onToken(text)` for each piece, resolves with the `done` stats |

`generateStream` reads the response body as a stream and splits it on blank lines
(`"\n\n"`), because each Server-Sent Event is `data: {json}` + a blank line. A chunk from the
network can end halfway through an event, so the unfinished part is kept in `buffer` until the
next chunk arrives. It uses `fetch` instead of the browser's `EventSource` because
`EventSource` can only send GET requests, and we need to POST the settings.

Errors from FastAPI (`{"detail": ...}`) are turned into readable messages such as
`prompt: String should have at least 1 character`.

### [js/ui.js](js/ui.js): drawing

`setStatus`, `showError`, `startOutput`, `appendToken`, `endOutput`, `setStats`,
`renderTokens`, `renderCandidates`, `renderModelInfo` (fills the Model panel with a list of specs and
a one-line architecture summary).

All text from the user or the model is inserted with **`textContent`, never `innerHTML`**, so
generated text like `<script>` is displayed, not run. Token chips show spaces as a faint `·` and line
breaks as `↵` so you can see them. Probability bars are scaled so the most likely word fills
the full width.

### [js/app.js](js/app.js): logic

```mermaid
stateDiagram-v2
    [*] --> Loading: page opens
    Loading --> Loading: /api/health says not ready (retry every 1.5 s)
    Loading --> Ready: model_loaded = true
    Ready --> Generating: Generate
    Generating --> Ready: done event
    Generating --> Ready: Stop (abort)
    Generating --> Ready: error (shown in red)
```

| Function | What it does |
|---|---|
| `waitForModel()` | Disables buttons, polls `/api/health` until the model is loaded, then shows model info |
| `readSettings()` | Reads the prompt and controls into the JSON the API expects (`seed` empty → `null`) |
| `generate()` | Starts the stream, appends each token to the output, shows stats, handles errors |
| `stop()` | `controller.abort()`: closes the connection; the backend notices and stops |
| `predict()` | Calls `/api/next-token`, draws tokens and candidate bars; clicking a candidate appends it and predicts again |
| `setBusy(busy)` | Swaps Generate ↔ Stop and switches the status between Ready and Writing |
| `setInspectOpen(open)` / `restoreInspect()` | Fold Look inside to the side or open it (and remember it); restore the saved state on load |
| `openModel()` / `closeModel()` | Open / close the Model panel (also closes on Esc or a click outside it) |
| `toggleTheme()` | Switches dark ↔ light and remembers the choice |
| `bindControls()` | Connects all buttons, sliders, the Look inside toggle and the Model panel |

---

## Using a different backend address

[js/api.js](js/api.js) decides where the API is:

```js
const API_BASE =
  location.protocol === "file:" ? "http://127.0.0.1:8000/api" : "/api";
```

- Served by the backend (normal case): `/api` on the same server.
- `index.html` opened directly as a file, or served by another local dev server (e.g. VS Code
  Live Server): change `API_BASE` to the full backend URL. The backend already allows requests
  from any `localhost` / `127.0.0.1` port (CORS setting in
  [../backend/app/config.py](../backend/app/config.py)).

---

## How to change things

| I want to… | Edit |
|---|---|
| Change colours | The variables at the top of `css/style.css` (light in `:root`, and the two identical dark blocks) |
| Start with Look inside collapsed | Add `is-collapsed` to `<aside id="inspect" class="side-col inspect">` in `index.html` (a saved choice in the browser still wins) |
| Change slider ranges / defaults | `min` / `max` / `value` on the `<input type="range">` in `index.html` (the backend rejects values above its limits: 300 tokens, temperature 2, top-k 200) |
| Show more next-word guesses | `predictNext(prompt, 10)` in `app.js` → up to 50 |
| Call a new backend endpoint | 1. add a function in `api.js` · 2. add a draw function in `ui.js` · 3. wire a button to it in `app.js` |

---

## Browser support

Any current Chrome, Edge, Firefox or Safari. Uses ES modules, `fetch` streaming,
`AbortController` and `Array.prototype.at`.
