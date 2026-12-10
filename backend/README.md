# Glass-GPT backend

The Python half of Glass-GPT. It does three things:

1. **Runs the model.** `glass_gpt/` is GPT-2 Small rebuilt from scratch in PyTorch.
2. **Serves a web API.** `app/` is a FastAPI server that exposes the model at `/api/...`.
3. **Serves the website.** The same server hands out the files in [`../frontend/`](../frontend).

> Frontend details: [../frontend/README.md](../frontend/README.md) ·
> How the model works: [../docs/HOW_IT_WORKS.md](../docs/HOW_IT_WORKS.md)

---

## Folder layout

```
backend/                 (started by ../run.py in the project folder)
├── requirements.txt     ← Python dependencies
│
├── glass_gpt/             THE MODEL (only PyTorch; knows nothing about the web)
│   ├── model.py         GPT2Config, GPT2Attention, GPT2MLP, GPT2Block, GlassGPT2
│   ├── download.py      get_model_dir(): find or download the checkpoint
│   └── explain.py       explain(): every step of one prediction (Architecture and Learn pages)
│
├── app/                 THE WEB SERVER (only HTTP; knows nothing about the maths)
│   ├── main.py          creates the FastAPI app, loads the model at startup, serves ../frontend
│   ├── routes.py        the /api endpoints
│   ├── schemas.py       request/response shapes and limits (validated automatically)
│   ├── model_service.py the bridge: holds the model, tokenizes, seeds, locks, decodes
│   └── config.py        host, port, paths, limits
│
├── scripts/             COMMAND-LINE TOOLS
│   ├── generate.py      generate text in the terminal
│   └── verify.py        prove the model matches Hugging Face's GPT-2
│
└── models/gpt2-124m/    downloaded automatically on first run (~525 MB)
```

How a request flows through the files:

```mermaid
flowchart LR
    B["Browser / curl"] -- "HTTP JSON" --> R["routes.py"]
    R -- "checks input" --> S["schemas.py"]
    R --> M["model_service.py"]
    M -- "text → token ids" --> T["tokenizer"]
    M -- "token ids" --> K["glass_gpt/model.py"]
    K -- "next token ids" --> M
    M -- "token ids → text" --> R
    R -- "JSON / streamed events" --> B
```

## Where the model folder is looked up

`get_model_dir()` in [backend/glass_gpt/download.py](glass_gpt/download.py) is used by
the server and both scripts. It picks the first location that is set:

```mermaid
flowchart TD
    A{"--model-dir argument given?<br/>(scripts only)"} -- yes --> P["use it"]
    A -- no --> B{"GLASS_MODEL_DIR env var set?"}
    B -- yes --> P
    B -- no --> C["use backend/models/gpt2-124m"]
    C --> P
    P --> E{"all 6 REQUIRED_FILES present?"}
    E -- yes --> OK["return path"]
    E -- no --> DL["snapshot_download from Hugging Face<br/>(only those 6 files)"] --> E2{"now complete?"}
    E2 -- yes --> OK
    E2 -- no --> ERR["raise FileNotFoundError"]
```

The 6 required files are `config.json`, `model.safetensors`, `tokenizer.json`,
`tokenizer_config.json`, `vocab.json` and `merges.txt`.

On Colab, point it at Google Drive so the download survives restarts:
`GLASS_MODEL_DIR=/content/drive/MyDrive/Glass-GPT/models/gpt2-124m`.

---

## Run the server

From the **project folder** (one level up), one command starts backend + frontend:

```bash
python run.py
```

[../run.py](../run.py) installs any missing packages from `requirements.txt`, starts this
server, and opens the browser. Step-by-step guide: [../HOW_TO_RUN.md](../HOW_TO_RUN.md).

`torch` installs the CPU build by default. For an NVIDIA GPU, install torch first using the
command from pytorch.org; the server uses the GPU automatically when one is available.

Output:

```
Loading Glass-GPT model ...
Model ready on cpu in 1.7s
Open http://127.0.0.1:8000
```

| Address | What's there |
|---|---|
| http://127.0.0.1:8000 | The website |
| http://127.0.0.1:8000/docs | Interactive API docs (try every endpoint in the browser) |
| http://127.0.0.1:8000/api/... | The API |

The **first** start downloads the model (~550 MB) into `models/gpt2-124m/`. Later starts take
about 2 seconds. Stop the server with **Ctrl+C**.

### Settings

Set these environment variables before `python run.py` to change the defaults:

| Variable | Default | Meaning |
|---|---|---|
| `GLASS_HOST` | `127.0.0.1` | Listen address. `0.0.0.0` makes it reachable from other devices on your network. |
| `GLASS_PORT` | `8000` | Port |
| `GLASS_MODEL_DIR` | `backend/models/gpt2-124m` | Where the checkpoint is stored or downloaded |

PowerShell example:

```powershell
$env:GLASS_PORT = "9000"; python run.py
```

Request limits live in [app/config.py](app/config.py): prompt ≤ 4,000 characters,
≤ 300 new tokens, top-k ≤ 200.

---

## API reference

All endpoints are under `/api`. Requests and responses are JSON. The examples below are real
responses from this server.

### `GET /api/health`

Is the server up and the model loaded? The website polls this at startup.

```bash
curl http://127.0.0.1:8000/api/health
```

```json
{"status": "ok", "model_loaded": true}
```

### `GET /api/model`

Model size and settings.

```bash
curl http://127.0.0.1:8000/api/model
```

```json
{
  "name": "Glass-GPT (GPT-2 Small)", "parameters": 124439808, "layers": 12, "heads": 12,
  "embedding_dim": 768, "vocab_size": 50257, "context_length": 1024,
  "device": "cpu", "load_seconds": 1.67
}
```

### `POST /api/generate`

Generate text and return it all at once.

| Field | Type | Default | Allowed | Meaning |
|---|---|---|---|---|
| `prompt` | string | required | 1–4,000 chars | Starting text |
| `max_new_tokens` | int | 60 | 1–300 | How many tokens to add |
| `temperature` | float | 0.8 | 0–2 | Randomness; `0` = greedy (always the most likely token) |
| `top_k` | int or null | 50 | 1–200 | Sample only from the k most likely tokens; `null` = no limit |
| `seed` | int or null | null | 0 – 2³²−1 | Same seed + same settings = same output |

```bash
curl -X POST http://127.0.0.1:8000/api/generate -H "Content-Type: application/json" -d '{"prompt": "The capital of France is", "max_new_tokens": 8, "temperature": 0}'
```

```json
{
  "prompt": "The capital of France is",
  "completion": " the capital of the French Republic, and",
  "new_tokens": 8, "seconds": 0.21, "tokens_per_second": 37.43
}
```

### `POST /api/generate/stream`

Same request body as `/api/generate`, but the answer arrives **token by token** as
[Server-Sent Events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events):
each event is a line `data: {json}` followed by a blank line. The website uses this one.

```bash
curl -N -X POST http://127.0.0.1:8000/api/generate/stream -H "Content-Type: application/json" -d '{"prompt": "Hello", "max_new_tokens": 4, "temperature": 0}'
```

```
data: {"type": "token", "text": ","}

data: {"type": "token", "text": " I"}

data: {"type": "token", "text": "'m"}

data: {"type": "token", "text": " sorry"}

data: {"type": "done", "new_tokens": 4, "seconds": 0.12, "tokens_per_second": 32.74}
```

| Event `type` | Fields | Meaning |
|---|---|---|
| `token` | `text` | New text to append (may be several characters, or a whole emoji) |
| `done` | `new_tokens`, `seconds`, `tokens_per_second` | Finished; always the last event |
| `error` | `message` | Something failed during generation |

Closing the connection early (the website's **Stop** button) stops generation after the
current token.

### `POST /api/next-token`

How the prompt is split into tokens, and the model's most likely next tokens.

| Field | Type | Default | Allowed |
|---|---|---|---|
| `prompt` | string | required | 1–4,000 chars |
| `k` | int | 10 | 1–50 |

```bash
curl -X POST http://127.0.0.1:8000/api/next-token -H "Content-Type: application/json" -d '{"prompt": "The capital of France is", "k": 3}'
```

```json
{
  "tokens": [
    {"id": 464, "text": "The"}, {"id": 3139, "text": " capital"}, {"id": 286, "text": " of"},
    {"id": 4881, "text": " France"}, {"id": 318, "text": " is"}
  ],
  "candidates": [
    {"id": 262, "text": " the", "probability": 0.08459},
    {"id": 783, "text": " now", "probability": 0.047947},
    {"id": 257, "text": " a", "probability": 0.04616}
  ]
}
```

### Errors

| Status | When | Body |
|---|---|---|
| `422` | Invalid input (empty prompt, temperature > 2, …) | `{"detail": [{"loc": ["body", "prompt"], "msg": "String should have at least 1 character", ...}]}` |
| `503` | Model still loading | `{"detail": "Model is still loading, try again shortly."}` |

### Calling the API from Python

```python
import requests

r = requests.post("http://127.0.0.1:8000/api/generate",
                  json={"prompt": "Once upon a time", "max_new_tokens": 40, "seed": 1})
print(r.json()["completion"])
```

---

## Command-line tools

No server needed for these. Run them from this `backend/` folder:

```bash
cd backend
```

```bash
python -m scripts.generate "Once upon a time" --max-new-tokens 60 --temperature 0.8 --seed 42
```

| Flag | Default | Meaning |
|---|---|---|
| `prompt` | required | Starting text |
| `--max-new-tokens` | 50 | Tokens to add |
| `--temperature` | 0.8 | `0` = greedy |
| `--top-k` | 50 | Sample from the k most likely tokens |
| `--seed` | none | Repeatable output |
| `--model-dir` | auto | Custom checkpoint folder |

```bash
python -m scripts.verify
```

Loads our model and Hugging Face's official GPT-2 from the same files and checks: same
parameter count (124,439,808), logits within 1e-3 (actual ≈ 7e-5), same next-token
predictions, and identical 20-token greedy output. Prints `PASS` on success.

> Use `python -m scripts.xxx` (not `python scripts/xxx.py`) so Python can find the `glass_gpt`
> package.

---

## Using the model in your own Python code

`glass_gpt` has no web dependencies, so it works on its own:

```python
from transformers import GPT2TokenizerFast
from glass_gpt import GlassGPT2
from glass_gpt.download import get_model_dir

model_dir = get_model_dir()                       # downloads on first use
tok = GPT2TokenizerFast.from_pretrained(model_dir)
model = GlassGPT2.from_pretrained(model_dir)       # eval mode, CPU

ids = tok("The meaning of life is", return_tensors="pt").input_ids
out = model.generate(ids, max_new_tokens=30, temperature=0.8, top_k=50)
print(tok.decode(out[0]))

for next_id in model.generate_stream(ids, max_new_tokens=10, temperature=0):
    print(tok.decode(next_id[0]), end="", flush=True)   # one token at a time
```

---

## How to extend the backend

**Add a new endpoint** (e.g. "count tokens"):

1. [app/schemas.py](app/schemas.py): add a request model and a response model.
2. [app/model_service.py](app/model_service.py): add a method on `ModelService` that does
   the work (wrap model use in `with self._lock:`).
3. [app/routes.py](app/routes.py): add `@router.post("/count-tokens", response_model=...)`
   calling `_require_model()` and then your service method.
4. Call it from [../frontend/js/api.js](../frontend/js/api.js).

**Change the model** (e.g. GPT-2 Medium): set `MODEL_ID = "openai-community/gpt2-medium"` in
[glass_gpt/download.py](glass_gpt/download.py) and point `GLASS_MODEL_DIR` at a new folder. The
architecture code reads its sizes from `config.json`, so nothing else changes.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'glass_gpt'` | Run from the `backend/` folder, and use `python -m scripts.verify` |
| `[Errno 10048] ... address already in use` | Another server is on port 8000. Stop it, or set `GLASS_PORT` |
| Website says "Backend offline" | The server isn't running. Start it with `python run.py` in the project folder |
| First start is slow | It's downloading ~550 MB once |
| `Xet Storage is enabled ... hf_xet not installed` | Harmless notice; optionally `pip install hf_xet` for faster downloads |
