# Glass-GPT — Complete Project & Interview Guide

> A self-contained technical reference explaining everything built in **Glass-GPT**, what every folder and file does, how the data flows visually, why key engineering choices were made, and how to explain the system cleanly in interviews.

---

## 1. Executive Summary (60-Second Pitch)

**Glass-GPT** is a full-stack, from-scratch implementation of **OpenAI's GPT-2 Small (124,439,808 parameters)** written in pure PyTorch, paired with a FastAPI streaming backend and a zero-build **Apple Liquid Glass Bento** web interface.

Instead of treating a language model as a black box, Glass-GPT turns it into a **glass box**:
- **Core Model (`backend/glass_gpt/`)**: Hand-built transformer decoder (`GPT2Config`, `GPT2Attention`, `GPT2MLP`, `GPT2Block`, `GlassGPT2`) that loads OpenAI's pretrained `safetensors` weights, verifies numerical parity against Hugging Face (`< 1e-3` max logit delta, identical greedy tokens), and supports **KV caching (`O(n)` decoding)**, **Top-k**, **Top-p (Nucleus)**, and **CTRL-style repetition penalty**.
- **Web Backend (`backend/app/`)**: Thread-safe FastAPI server streaming tokens over **Server-Sent Events (SSE)** with per-token confidence probabilities, top-3 alternatives, next-token distributions, and full 12-layer / 12-head introspection traces.
- **Interactive UI (`frontend/`)**: Vanilla HTML/CSS/ES-module studio featuring a **3D moving Liquid Glass logo**, **Studio** (Confidence Highlighting, Live Speedometer, History, Export), **Compare A/B**, **Branch Tree**, **3D Interactive Forward Pass Stack**, **Per-Head Attention Explorer (Matrix & SVG Arcs)**, and **11 animated lessons**.
- **Deployment & CI**: Automated `pytest` + `node --check` GitHub Actions CI, local one-command launcher (`run.py` with CUDA/MPS/CPU auto-detection), and live **Hugging Face Spaces** deployment via `app.py` (`gradio.Server` + `@spaces.GPU`).

---

## 2. System Architecture & Data Flow

### End-to-End Architecture

```mermaid
flowchart TB
    subgraph Client["Browser (frontend/ — Vanilla HTML/CSS/ES Modules)"]
        UI1["Studio / Compare / Branch Tree<br/>(index.html + app.js + ui.js)"]
        UI2["3D Stack & Architecture Explorer<br/>(architecture.html + architecture.js)"]
        UI3["11 Interactive Lessons<br/>(learn.html + learn.js)"]
        APIJS["api.js (fetch + SSE stream parser)"]
        UI1 & UI2 & UI3 --> APIJS
    end

    subgraph Entry["Entrypoint Layer"]
        RUN["Local: run.py<br/>(127.0.0.1:8000)"]
        HF["HF Space: app.py<br/>(gradio.Server on 0.0.0.0:7860 + @spaces.GPU)"]
    end

    subgraph Server["FastAPI Backend (backend/app/)"]
        ROUTES["routes.py<br/>/api/health, /model, /generate,<br/>/generate/stream, /next-token, /explain"]
        SCHEMAS["schemas.py<br/>Pydantic v2 input/output validation"]
        SVC["model_service.py<br/>ModelService singleton + threading.Lock"]
        ROUTES --> SCHEMAS --> SVC
    end

    subgraph Engine["Pure PyTorch ML Core (backend/glass_gpt/)"]
        DL["download.py<br/>Fetch 6 files from HF Hub"]
        MOD["model.py<br/>GlassGPT2 (124.4M params, KV Cache,<br/>Top-k/Top-p, Repetition Penalty)"]
        EXP["explain.py<br/>12-head attention + Logit Lens"]
        SVC --> MOD & EXP
        DL --> MOD
    end

    APIJS <-- "HTTP JSON / SSE" --> ROUTES
    RUN & HF --> ROUTES
```

### Dual-Mode Serving (Local vs. Hugging Face Spaces)

```mermaid
flowchart LR
    A{"Where is it running?"} -->|Local Machine| B["python run.py<br/>Auto-installs deps + opens browser"]
    B --> C["backend/app/main.py<br/>FastAPI on 127.0.0.1:8000<br/>Device: cuda → mps → cpu"]
    A -->|Hugging Face Space| D["python app.py<br/>gradio.Server + @spaces.GPU"]
    D --> E["Explicit routes (/css, /js, /img, /)<br/>so /gradio_api/* stays unblocked<br/>Device: GLASS_DEVICE=cpu"]
```

---

## 3. Complete Repository & File-by-File Map

```text
Glass-GPT/
├── app.py                      # Hugging Face Space entrypoint (gradio.Server + ZeroGPU)
├── run.py                      # Local 1-command launcher (deps check + server + browser)
├── start.bat                   # Windows double-click wrapper for run.py
├── requirements.txt            # Root dependencies mounted by Hugging Face Space builder
├── .gitignore                  # Ignores models/, __pycache__/, .pytest_cache/, IDE files
├── .gitattributes              # Git LFS rules from Hugging Face Space
├── README.md                   # HF Space YAML frontmatter + project overview
├── HOW_TO_RUN.md               # End-user setup, options, and troubleshooting guide
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions CI: pytest + JS syntax check
├── backend/
│   ├── requirements.txt        # Core Python packages (torch, safetensors, transformers, fastapi, uvicorn)
│   ├── README.md               # Backend architecture & curl/Python API reference
│   ├── glass_gpt/              # Pure PyTorch model package (zero web dependencies)
│   │   ├── __init__.py         # Exports GPT2Config, GlassGPT2, default_device
│   │   ├── model.py            # Transformer layers, weight loader, KV cache, sampling
│   │   ├── explain.py          # Step-by-step trace (embeddings, 12 heads, logit lens)
│   │   └── download.py         # Snapshot downloader for the 6 required GPT-2 files
│   ├── app/                    # FastAPI web server & inference service
│   │   ├── __init__.py         # Package marker
│   │   ├── config.py           # Env vars (GLASS_HOST/PORT/MODEL_DIR) + safety caps
│   │   ├── schemas.py          # Pydantic request/response contracts
│   │   ├── model_service.py    # Thread-safe model holder, tokenizer, SSE decoder
│   │   ├── routes.py           # /api/* endpoints + async Queue SSE bridge
│   │   └── main.py             # FastAPI app, startup lifespan, static frontend mount
│   ├── scripts/                # CLI utilities (no web server needed)
│   │   ├── __init__.py         # Package marker
│   │   ├── generate.py         # Terminal text generation CLI
│   │   └── verify.py           # Proves numerical equivalence with Hugging Face GPT-2
│   └── tests/                  # Automated unit & integration tests
│       ├── test_model.py       # Tests weight tying, KV cache, top-p, repetition penalty, explain()
│       └── test_api.py         # Tests API routes, SSE streaming, 422 validation, static files
├── frontend/
│   ├── README.md               # Frontend architecture & design guide
│   ├── index.html              # Studio + Compare A/B + Branch Tree + Model/History sheets
│   ├── architecture.html       # 3D Forward Pass Stack + 8-step Architecture Explorer
│   ├── learn.html              # 11 interactive lessons from tokenization to training
│   ├── css/
│   │   └── style.css           # Apple Liquid Glass theme, Bento grids, 3D logo & 3D stack CSS
│   ├── img/
│   │   ├── logo.svg            # Frosted crystal glass prism logo (used in README/docs)
│   │   └── favicon.svg         # Browser tab favicon
│   └── js/
│       ├── api.js              # All fetch() calls & SSE stream chunk parser
│       ├── ui.js               # Safe DOM rendering (textContent only), tooltip, speedometer
│       ├── theme.js            # Light/Dark Liquid Glass switcher + 3D cube logo mounter
│       ├── app.js              # Studio, Compare A/B, Branch Tree, History, Export logic
│       ├── architecture.js     # 3D Stack controller, drag-orbit, Per-Head Matrix/Arcs, Logit Lens
│       └── learn.js            # Interactive animations & live demos for all 11 lessons
├── docs/
│   ├── HOW_IT_WORKS.md         # Deep mathematical walkthrough of GPT-2 Small
│   ├── ARCHITECTURE_PAGE.md    # Guide to the 8-step Architecture page
│   └── PROJECT_GUIDE.md        # This handbook
└── notebooks/
    └── untitled0.py            # Original Google Colab notebook prototype
```

### Detailed File Responsibility Reference

#### Root & Launchers
| File | Responsibility | Key Details |
|---|---|---|
| [run.py](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/run.py) | Local one-command launcher | Checks Python `>= 3.10`, auto-installs missing packages from `backend/requirements.txt`, polls `/api/health` in a background thread to open the browser when ready, runs `uvicorn`. |
| [app.py](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/app.py) | Hugging Face ZeroGPU Space server | Imports `spaces` before `torch`, loads `backend/app` as `backend_app` via `importlib.util` (prevents circular shadowing with root `app.py`), uses `gr.Server` + `@spaces.GPU`, mounts `/css`, `/js`, `/img` and HTML pages explicitly so `/gradio_api/*` is never blocked, binds `0.0.0.0:7860` with `GLASS_DEVICE=cpu`. |
| [requirements.txt](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/requirements.txt) | Root dependencies for HF Spaces | Lists `safetensors`, `huggingface_hub`, `transformers`, `fastapi`, `uvicorn` directly (HF mounts only root `requirements.txt` during build). |
| [start.bat](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/start.bat) | Windows launcher | `cd`s to project folder and executes `python run.py`. |
| [.github/workflows/ci.yml](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/.github/workflows/ci.yml) | Automated CI pipeline | On push/PR to `main`, installs backend + `pytest` + `httpx`, runs `pytest -v`, and syntax-checks all `frontend/js/*.js` files with Node 20. |

#### Core ML Package (`backend/glass_gpt/`)
| File | Responsibility | Key Symbols |
|---|---|---|
| [__init__.py](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/backend/glass_gpt/__init__.py) | Package exports | `GPT2Config`, `GlassGPT2`, `default_device`. |
| [model.py](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/backend/glass_gpt/model.py) | Complete GPT-2 PyTorch implementation | `default_device()`, `GPT2Config`, `GPT2Attention` (with KV cache), `GPT2MLP` (`GELU approximate="tanh"`), `GPT2Block`, `GlassGPT2` (`from_pretrained`, `_apply_repetition_penalty`, `_sample_token`, `generate_stream_detailed`, `generate_stream`, `generate`, `next_token_probs`). |
| [explain.py](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/backend/glass_gpt/explain.py) | Forward-pass telemetry recorder | `explain()` captures truncated embedding vectors (`48` of `768` dims), all `12` attention head matrices `(12, T, T)` + head mean, per-token `hidden_norm`, intermediate Logit Lens top-3 guesses per block, final LayerNorm vector, logit min/max, and top-k predictions. |
| [download.py](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/backend/glass_gpt/download.py) | Checkpoint resolver & downloader | `get_model_dir()` resolves `--model-dir` → `GLASS_MODEL_DIR` → `backend/models/gpt2-124m` and downloads only the 6 required files from `openai-community/gpt2`. |

#### Web Server (`backend/app/`)
| File | Responsibility | Key Symbols |
|---|---|---|
| [config.py](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/backend/app/config.py) | Server configuration & limits | `HOST` (`127.0.0.1`), `PORT` (`8000`), `MODEL_DIR`, `MAX_PROMPT_CHARS=4000`, `MAX_NEW_TOKENS=300`, `MAX_TOP_K=200`, `MAX_EXPLAIN_TOKENS=64`, `CORS_ORIGIN_REGEX`. |
| [schemas.py](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/backend/app/schemas.py) | Pydantic validation schemas | `GenerateRequest`, `ExplainRequest`, `NextTokenRequest`, `GenerateResponse`, `ExplainResponse`, `LayerStep`, `NextTokenResponse`, `ModelInfo`, `Health`. |
| [model_service.py](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/backend/app/model_service.py) | Thread-safe ML bridge | `ModelService` singleton (`service`) owning `model`, `tokenizer`, `device`, and `threading.Lock()`. Handles seeding, UTF-8 safe token streaming, `explain()`, and `next_token()`. |
| [routes.py](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/backend/app/routes.py) | HTTP API & SSE endpoints | `/api/health`, `/api/model`, `/api/generate`, `/api/next-token`, `/api/explain`, `/api/generate/stream` (worker thread → `asyncio.Queue` → `StreamingResponse` + `threading.Event` cancel). |
| [main.py](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/backend/app/main.py) | Local FastAPI entrypoint | Startup `lifespan` loads the model in a threadpool, attaches CORS, includes `/api` router, and mounts `frontend/` at `/`. |

#### CLI & Tests (`backend/scripts/`, `backend/tests/`)
| File | Responsibility | Key Details |
|---|---|---|
| [generate.py](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/backend/scripts/generate.py) | Terminal generation CLI | Supports `--max-new-tokens`, `--temperature`, `--top-k`, `--top-p`, `--repetition-penalty`, `--seed`, `--no-cache`, `--model-dir`. |
| [verify.py](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/backend/scripts/verify.py) | Hugging Face parity check | Compares `GlassGPT2` vs `GPT2LMHeadModel` (`attn_implementation="eager"`): checks exact param count (`124,439,808`), max logit diff `< 1e-3`, matching next tokens, and identical 20-token greedy output (KV-cached and uncached). |
| [test_model.py](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/backend/tests/test_model.py) | Model unit tests | 4 fast tests on a tiny `GPT2Config` (no internet/checkpoint download required). |
| [test_api.py](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/backend/tests/test_api.py) | API & static integration tests | 4 FastAPI `TestClient` tests with a dummy tokenizer verifying endpoints, SSE events, 422 errors, and frontend assets. |

#### Frontend (`frontend/`)
| File | Responsibility | Key Details |
|---|---|---|
| [index.html](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/frontend/index.html) | Main workspace shell | Floating Liquid Glass toolbar, mode switcher (`Studio`, `Compare A/B`, `Branch Tree`), prompt presets, Studio 4-tile Bento Grid, Model & History sheet dialogs. |
| [architecture.html](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/frontend/architecture.html) | Neural inspection page | Interactive **3D Forward Pass Stack** + HUD, 8-step pipeline strip, and 12-column Bento grid for Steps 1–8. |
| [learn.html](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/frontend/learn.html) | Interactive curriculum | Sticky lesson sidebar + 11 animated lessons covering tokenization, embeddings, LayerNorm, Q/K/V, attention math, GELU, shortcuts, sampling, generation, and training. |
| [css/style.css](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/frontend/css/style.css) | Complete visual system | Light & Dark Apple Liquid Glass variables, 12-col Bento grid, macOS hairline sliders & toggles, 3D CSS prism logo, 3D Transformer Stack slabs, lesson diagrams. |
| [js/theme.js](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/frontend/js/theme.js) | Theme & 3D logo mounter | Syncs `data-theme` (`light`/`dark`) via `localStorage` + `prefers-color-scheme`; mounts the 6-face 3D rotating crystal cube logo with pointer-reactive tilt. |
| [js/api.js](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/frontend/js/api.js) | Network layer | Only JS file calling `fetch()`; parses FastAPI 422 errors and buffers chunked SSE `data: {...}\n\n` lines. |
| [js/ui.js](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/frontend/js/ui.js) | Safe DOM renderer | Inserts all user/model text strictly via `textContent` (prevents XSS), renders confidence-colored token spans + hover tooltip, live speedometer, Look Inside bars, Model & History drawers. |
| [js/app.js](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/frontend/js/app.js) | Main workspace controller | Wires Studio streaming, Compare A/B, Branch Tree exploration, `localStorage` history (up to 30 runs), and `.md`/`.json` export. |
| [js/architecture.js](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/frontend/js/architecture.js) | Architecture & 3D controller | Builds the 15-slab 3D stack, runs `Trace 3D Pass`, handles drag-to-orbit + camera presets, Per-Head Attention (`Avg` + `H1`–`H12`) in Matrix or SVG Arcs view, and Logit Lens. |
| [js/learn.js](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/frontend/js/learn.js) | Lesson animations | Drives live tokenization, embedding scan, Q/K/V bars, 9-step attention walkthrough, interactive GELU curve, gradient descent demo, and dropout toggle. |

---

## 4. Deep Dive: Inside the PyTorch Model (`backend/glass_gpt/`)

### Model Dimensions & Parameter Accounting (`124,439,808` Total)

| Component | Shape / Formula | Parameters | % Share |
|---|---|---:|---:|
| `wte` (Token Embedding, tied with `lm_head`) | `50,257 × 768` | `38,597,376` | 31.0% |
| `wpe` (Learned Position Embedding) | `1,024 × 768` | `786,432` | 0.6% |
| `h[0..11]` (12 Transformer Blocks × `7,087,872`) | `ln_1 + attn + ln_2 + mlp` | `85,054,464` | 68.4% |
| `ln_f` (Final LayerNorm) | `768 + 768` | `1,536` | <0.01% |
| **Total** | | **`124,439,808`** | **100%** |

Inside **each** `GPT2Block`:
- `ln_1` (`1,536`) → `attn.c_attn` (`768 → 2304`, `1,771,776`) → 12-head causal attention (`head_dim = 64`) → `attn.c_proj` (`768 → 768`, `590,592`) → **Residual `+`**
- `ln_2` (`1,536`) → `mlp.c_fc` (`768 → 3072`, `2,362,368`) → `GELU(approximate="tanh")` → `mlp.c_proj` (`3072 → 768`, `2,360,064`) → **Residual `+`**

### Pretrained Checkpoint Alignment (`GlassGPT2.from_pretrained`)
Three subtle details make OpenAI's weights load cleanly into standard PyTorch modules:
1. **Weight Tying**: `self.lm_head.weight = self.wte.weight` shares the same tensor (saves ~38.6M parameters and aligns input/output token geometry).
2. **`Conv1D` → `nn.Linear` Transposition**: OpenAI stored linear weights as `(in_features, out_features)`, whereas PyTorch `nn.Linear` stores `(out_features, in_features)`. `from_pretrained` transposes (`tensor.t()`) by **layer name suffix** (`attn.c_attn.weight`, `attn.c_proj.weight`, `mlp.c_fc.weight`, `mlp.c_proj.weight`) rather than by shape—critical because `attn.c_proj.weight` is square `(768, 768)`, so a shape check alone would miss it.
3. **GELU Tanh Approximation**: GPT-2 was trained with `"gelu_new"` (`nn.GELU(approximate="tanh")`). Using exact GELU creates noticeable logit drift.

### KV Cache Mechanics (`O(n²)` → `O(n)` per step)

```mermaid
sequenceDiagram
    participant Gen as generate_stream_detailed
    participant Model as GlassGPT2
    participant Attn as GPT2Attention (×12)

    Note over Gen,Attn: Step 0 (Prefill): full prompt (B, T)
    Gen->>Model: forward(context, past_key_values=None, use_cache=True)
    Model->>Attn: Compute Q, K, V for all T tokens (is_causal=True)
    Attn-->>Gen: Return logits + cache [(K_0..T, V_0..T) × 12]

    Note over Gen,Attn: Steps 1..N (Cached): only 1 new token (B, 1)
    Gen->>Model: forward(next_id, past_key_values=presents, use_cache=True)
    Model->>Attn: Compute Q_new, K_new, V_new; concat onto past K, V
    Attn->>Attn: t==1 → attends to all past+new keys (is_causal=False)
    Attn-->>Gen: Return next logits + updated cache
```

*Edge case guard*: When `past_key_values[0][0].size(2) >= 1024` (`n_positions`), `generate_stream_detailed` safely falls back to slicing `input_ids[:, -1024:]` without stale shifted position indices.

### Decoding Pipeline (`_sample_token`)

```mermaid
flowchart LR
    L["Raw Logits (1, 50257)"] --> R["Raw Softmax → Confidence & Top-3 Alts"]
    L --> P["Repetition Penalty<br/>(>0: /p, <0: *p)"]
    P --> G{"T == 0?"}
    G -- yes --> A["argmax (Greedy)"]
    G -- no --> T["logits / T"]
    T --> K["Top-k Filter<br/>(below k-th → -∞)"]
    K --> N["Top-p Nucleus<br/>(cum_prob - p >= top_p → -∞)"]
    N --> S["Softmax + torch.multinomial"]
```

---

## 5. Deep Dive: FastAPI Backend & Streaming (`backend/app/`)

### Why `Thread + asyncio.Queue` for SSE Streaming
PyTorch generation is synchronous CPU/GPU-bound Python code. Running it directly inside an `async def` route would freeze FastAPI's event loop. Instead, `routes.py` (`generate_stream`) runs `service.stream_events(...)` inside a daemon `threading.Thread` and pushes events onto an `asyncio.Queue` via `loop.call_soon_threadsafe`.
- **Cancellation**: Clicking **Stop** in the browser triggers `AbortController.abort()`. When the SSE generator exits its `finally` block, it sets `stop.set()`, halting the worker thread after the current token and releasing `service._lock`.
- **Safe UTF-8 / Emoji Decoding**: A single emoji can span 2–3 BPE tokens; decoding an incomplete byte sequence yields `"\ufffd"`. `stream_events` decodes `new_ids` cumulatively and only emits a `"token"` event when `not text.endswith("\ufffd") and len(text) > len(sent)`.

### API Endpoints Reference

| Method + Path | Purpose | Key Input / Output |
|---|---|---|
| `GET /api/health` | Readiness probe | `{status: "ok", model_loaded: bool}` |
| `GET /api/model` | Architecture specs | Parameter count, layers, heads, dims, device, load time |
| `POST /api/generate` | Blocking completion | Prompt + decoding knobs → `{completion, new_tokens, seconds, tokens_per_second, use_cache}` |
| `POST /api/generate/stream` | Live token SSE stream | Streams `{"type":"token","text","id","prob","alts"}` and `{"type":"done",...}` |
| `POST /api/next-token` | Tokenization + top-k | `{prompt, k}` → `{tokens: [{id,text}], candidates: [{id,text,probability}]}` |
| `POST /api/explain` | Full internal trace | Max `64` tokens → embeddings (`48` dims), `12` layers (`attention`, `attention_heads`, `hidden_norm`, `top`), `final_hidden`, `logit_range`, `prediction` |

---

## 6. Deep Dive: Frontend & UI Features (`frontend/`)

### Unidirectional JS Dependency Flow

```mermaid
flowchart LR
    H1["index.html"] --> APP["app.js"]
    H2["architecture.html"] --> ARCH["architecture.js"]
    H3["learn.html"] --> LEARN["learn.js"]
    APP & ARCH & LEARN --> API["api.js (only fetch caller)"]
    APP & ARCH & LEARN --> UI["ui.js (safe DOM helpers)"]
    APP & ARCH & LEARN --> TH["theme.js (Light/Dark + 3D Prism Logo)"]
```

### Key Interactive Features Built
1. **Apple Liquid Glass Bento UI & 3D Moving Logo**: Translucent `backdrop-filter` tiles with specular top highlights, native `SF Pro` / `SF Mono` typography, automatic OS light/dark syncing, and a 6-face CSS 3D glass prism cube (`theme.js`) that levitates, orbits, and tilts toward the pointer.
2. **Studio Mode (`index.html`)**:
   - **Prompt & Sampling Presets**: One-click prompt chips (*Story*, *Code*, *Facts*, *Poetry*, *Reasoning*) and sampling profiles (*Precise*, *Balanced*, *Creative*).
   - **KV Cache Toggle + Live Speedometer**: Compare `O(n)` vs `O(n²)` speed live in `tok/s`.
   - **Confidence Token Highlighting**: Colors generated tokens by raw probability (`>= 45%` green, `15–45%` amber, `< 15%` red) with hover tooltips displaying the token ID, confidence %, and top-3 alternatives.
   - **Look Inside Sidebar, History & Export**: Live BPE token chips + clickable next-token bars, `localStorage` History sheet (up to 30 runs), Copy, `.md`, and `.json` export.
3. **Compare A/B Mode**: Side-by-side runs on a shared prompt with independent `Temp`, `Top-k`, `Length`, and `KV Cache` toggles.
4. **Branch Tree Mode**: Interactive multi-step probability tree expanding top-5 candidates on click, with path preview and **Send to Studio**.
5. **Architecture Explorer & 3D Forward Pass Stack (`architecture.html`)**:
   - **15-Slab 3D Stack**: Drag-to-orbit (`Iso`, `Front`, `Side`, `Orbit`), animated `Trace 3D Pass` signal pulse, and live HUD showing residual shape, norm, top attended token, and Logit Lens predictions.
   - **Per-Head Attention Explorer**: Inspect `Avg (12)` or individual heads `H1`–`H12` in either **Matrix** heatmap or **SVG Arcs** view.
6. **Learn Mode (`learn.html`)**: 11 animated lessons walking through tokenization, embeddings, positional encoding, LayerNorm, Q/K/V, attention math, GELU, residual shortcuts, sampling, generation, and training.

---

## 7. Testing, Verification & CI/CD

- **Reference Verification (`backend/scripts/verify.py`)**: Loads both `GlassGPT2` and Hugging Face's `GPT2LMHeadModel` (`attn_implementation="eager"`), asserting identical `124,439,808` parameter count, `< 1e-3` max logit difference, matching next-token argmax, and token-for-token identical 20-token greedy generation (both KV-cached and uncached).
- **Automated Test Suite (`backend/tests/`)**: 8 fast unit & FastAPI integration tests (`pytest -v`) using a lightweight `GlassGPT2` config so CI finishes in seconds without downloading 550 MB weights.
- **GitHub Actions (`.github/workflows/ci.yml`)**: Runs `pytest -v` and `node --check frontend/js/*.js` on every push/PR to `main`.

---

## 8. Deployment Details (Hugging Face ZeroGPU Space)

Hosting on a free **Hugging Face ZeroGPU (`sdk: gradio`)** Space required four specific architectural solutions in [app.py](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/app.py) and [requirements.txt](file:///Users/sks/Desktop/AI-ML%20Projects/My-GPT/Glass-GPT/requirements.txt):
1. **No `-r backend/requirements.txt` in root `requirements.txt`**: HF mounts only the single root `requirements.txt` at `/tmp/requirements.txt`, so dependencies are listed directly at the root.
2. **Avoid Package Shadowing**: `importlib.util.spec_from_file_location("backend_app", ...)` loads `backend/app/` without colliding with root `app.py`.
3. **ZeroGPU Compliance with Custom UI**: Uses Gradio 6's `gr.Server` (which subclasses `FastAPI`), imports `spaces` before `torch`, registers `@app.api(name="gpu_generate")` with `@spaces.GPU`, launches via `app.launch(ssr_mode=False)` (avoiding port `7860` bind conflicts and Node SSR proxy issues), and sets `GLASS_DEVICE=cpu` so FastAPI routes run reliably without hitting ZeroGPU's daily quota.
4. **Explicit Asset Mounts**: Mounts `/css`, `/js`, `/img` and explicit HTML routes instead of a catch-all `"/"` mount so Gradio's internal `/gradio_api/startup-events` probe returns `200 OK` instead of `404`.

---

## 9. Interview Q&A Cheat Sheet

**Q1. Why rebuild GPT-2 Small from scratch instead of just calling Hugging Face `model.generate()`?**
> To gain full visibility and control over every tensor operation—weight tying, `Conv1D` weight transposition, `gelu_new` tanh approximation, KV-cache slicing, custom decoding filters (`top_k`, `top_p`, `repetition_penalty`), and extracting per-head attention matrices and intermediate Logit Lens predictions (`explain.py`).

**Q2. How did you verify your custom PyTorch implementation is mathematically exact?**
> In `scripts/verify.py`, I load the exact same `model.safetensors` weights into `GlassGPT2` and Hugging Face's `GPT2LMHeadModel` (`attn_implementation="eager"`). Parameter counts match (`124,439,808`), logits match within `< 1e-3` (float32 rounding ~`5e-5`), and 20 tokens of greedy generation match token-for-token both with and without the KV cache.

**Q3. Explain a tricky bug you caught when loading OpenAI's pretrained weights.**
> OpenAI's original TensorFlow/Conv1D checkpoints store weight matrices as `(in_features, out_features)`, whereas PyTorch `nn.Linear` stores `(out_features, in_features)`. You must transpose by parameter **name** rather than shape, because `attn.c_proj.weight` is square `(768, 768)`—a shape-only check wouldn't catch it being transposed! Also GPT-2 requires `nn.GELU(approximate="tanh")`, not exact GELU.

**Q4. How does your KV cache work, and what happens at the 1,024-token context limit?**
> On the first pass (prefill), `GPT2Attention` computes `K` and `V` for all `T` tokens using `is_causal=True` and returns `(K, V)` per layer. On subsequent steps (`t = 1`), only the newest token passes through embeddings and projections, concatenates onto cached `K, V`, and runs `scaled_dot_product_attention` with `is_causal=False` (since the single new token attends to all past+current keys). Because GPT-2 uses learned absolute position embeddings (`wpe` size `1,024`), if total length reaches `1,024`, `generate_stream_detailed` resets and recomputes on `input_ids[:, -1024:]` so position indices stay exact.

**Q5. How do `temperature`, `top_k`, `top_p`, and `repetition_penalty` interact?**
> First, `repetition_penalty` scales logits of previously seen tokens (`score / penalty` if positive, `score * penalty` if negative). If `temperature == 0`, we take `argmax`. Otherwise we divide by `temperature`, mask anything below the `k`-th highest logit (`top_k`), sort and mask tokens after cumulative softmax mass exceeds `top_p` (always keeping at least the top-1 token), and sample via `torch.multinomial`. Meanwhile, the UI still receives the raw unwarped softmax probability for honest confidence visualization.

**Q6. Why does `explain.py` recompute attention scores manually instead of reading them from `GPT2Block`?**
> `GPT2Attention` uses PyTorch's fused `F.scaled_dot_product_attention` for speed and memory efficiency, which does not return the `(H, T, T)` attention weight matrix. In `explain.py`, we recompute `softmax((Q @ K^T) / sqrt(D))` with the causal mask per block so the UI can visualize all 12 individual heads without slowing down normal generation.

**Q7. Why does `ModelService` use a `threading.Lock()` and a worker thread + `asyncio.Queue`?**
> Synchronous PyTorch inference saturates the CPU/GPU and uses PyTorch's global RNG seed (`torch.manual_seed`), so a lock serializes requests to keep seeded runs deterministic. Running generation in a background thread feeding an `asyncio.Queue` keeps FastAPI's async event loop responsive so `/api/health` and other requests aren't blocked, and an `AbortController` disconnect triggers a `threading.Event` to stop generation cleanly.

**Q8. How did you handle streaming emojis / multi-byte tokens and XSS safety?**
> Emojis and rare UTF-8 characters can span multiple BPE tokens; decoding one token at a time produces replacement characters (`"\ufffd"`). `ModelService.stream_events` decodes all generated IDs cumulatively and only emits new text once it doesn't end with `"\ufffd"`. On the frontend, `ui.js` inserts all text exclusively via `textContent` (never `innerHTML`) so generated HTML/scripts cannot execute.

**Q9. What was the hardest deployment challenge on Hugging Face Spaces?**
> Docker Spaces became paid-only, so we deployed using the free Gradio ZeroGPU SDK (`gr.Server` + `@spaces.GPU`) while keeping our custom HTML/CSS/JS frontend. We had to avoid `root app.py` shadowing `backend/app/` using `importlib.util`, list dependencies directly in root `requirements.txt`, disable Gradio SSR (`ssr_mode=False`), and mount `/css`, `/js`, `/img` explicitly rather than `"/"` so Gradio's `/gradio_api/startup-events` health check wasn't caught as a `404`.

**Q10. What would you improve next if given more time?**
> Add `bfloat16`/`float16` precision on CUDA/MPS, a pure-Python byte-level BPE tokenizer (`vocab.json` + `merges.txt`) to drop the `transformers` runtime dependency, an MLP neuron activation inspector in `explain.py`, and an optional mini fine-tuning / LoRA lab.
