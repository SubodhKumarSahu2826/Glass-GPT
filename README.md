---
title: Glass-GPT
emoji: 🧊
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
---

<p align="center">
  <img src="frontend/img/logo.svg" width="120" alt="Glass-GPT crystal prism logo">
</p>

<h1 align="center">Glass-GPT</h1>

<p align="center">
  GPT-2 Small (124M) rebuilt from scratch in PyTorch with KV caching, nucleus sampling, and an interactive 3D Apple Liquid Glass studio for live neural inspection.
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/SubodhKumarSahu2826/Glass-GPT">Live Demo (HF Space)</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="#features">Features</a> ·
  <a href="#under-the-hood">Under the hood</a> ·
  <a href="docs/PROJECT_GUIDE.md">Full Project Guide</a>
</p>

## About the project

**Glass-GPT** implements the full GPT-2 Small (124,439,808 parameters) transformer decoder from scratch in PyTorch—including embeddings, 12 causal multi-head self-attention blocks with **KV caching**, GELU (`tanh`) MLPs, layer normalization, and tied LM head weights—and loads OpenAI's official pretrained weights (`openai-community/gpt2`).

It runs locally on **CUDA**, **Apple Silicon (`MPS`)**, or **CPU** with zero Node/npm build steps, and is also deployed live on Hugging Face Spaces.

## Getting started

You need Python 3.10 or newer, ~3 GB of disk space, and ~2 GB of free RAM.

```bash
git clone https://github.com/SubodhKumarSahu2826/Glass-GPT.git
cd Glass-GPT
python run.py
```

The first run installs any missing Python dependencies and downloads the GPT-2 Small checkpoint (~550 MB) from Hugging Face. Subsequent runs start in ~2 seconds and open `http://127.0.0.1:8000` automatically.

See [HOW_TO_RUN.md](HOW_TO_RUN.md) for troubleshooting and environment variables (`GLASS_HOST`, `GLASS_PORT`, `GLASS_MODEL_DIR`, `GLASS_DEVICE`).

## Features

### Studio (`index.html`)
- **Apple Liquid Glass Bento UI & 3D Prism Logo**: Spatial glassmorphism in Light & Dark modes with an interactive 3D rotating crystal logo.
- **Prompt & Sampling Presets**: One-click prompt chips (*Story*, *Code*, *Facts*, *Poetry*, *Reasoning*) and sampling profiles (*Precise*, *Balanced*, *Creative*).
- **Modern Decoding Controls**: `Length`, `Temperature`, `Top-k`, **Top-p (Nucleus Sampling)**, **Repetition Penalty**, and deterministic `Seed`.
- **KV Cache Toggle + Live Speedometer**: Switch between `O(n)` KV-cached decoding and `O(n²)` full recomputation while watching live `tok/s` throughput.
- **Confidence Token Highlighting**: Color-codes generated tokens by model confidence and displays exact probabilities + top-3 alternatives on hover.
- **Look Inside Sidebar**: Live BPE token breakdown and clickable next-token probability bars.
- **Compare A/B Mode**: Run two decoding configurations side-by-side on the same prompt.
- **Interactive Branch Tree**: Explore top-5 candidate continuations as a clickable multi-step tree and send any path back to Studio.
- **History & Export**: Local generation history drawer (`localStorage`) plus 1-click Copy, `.md`, and `.json` export.

### Architecture Explorer (`architecture.html`)
- **Interactive 3D Forward Pass Stack**: Drag-to-orbit 15-slab 3D tower (`EMB` → `B1`–`B12` → `LN_F` → `HEAD`) with animated signal tracing (`Trace 3D Pass`) and a live Layer Telemetry HUD.
- **8-Stage Live Pipeline**: Inspect tokenization, token/position embeddings, all 12 transformer blocks, final LayerNorm, LM head logits, and probabilities.
- **Per-Head Attention Explorer**: Inspect the 12-head average or each individual attention head (`H1`–`H12`) in **Matrix** heatmap or **SVG Arcs** view.
- **Logit Lens**: Watch the model's top prediction sharpen layer by layer.

### Learn (`learn.html`)
- 11 interactive, animated lessons explaining tokenization, embeddings, positional encodings, LayerNorm, Q/K/V attention, GELU, residual shortcuts, sampling, generation loops, and training.

## Under the hood

| Property | Value |
|---|---|
| Parameters | 124,439,808 |
| Transformer blocks | 12 |
| Attention heads | 12 per block (`head_dim = 64`) |
| Embedding size | 768 |
| Feed-forward size | 3,072 (`GELU approximate="tanh"`) |
| Vocabulary | 50,257 byte-level BPE tokens |
| Context window | 1,024 tokens |
| Compute devices | Auto-detects `CUDA` → Apple `MPS` → `CPU` |

### Project structure

```text
Glass-GPT/
├── app.py                      Hugging Face Space entrypoint (gradio.Server + ZeroGPU)
├── run.py                      Local 1-command launcher (FastAPI + static frontend)
├── start.bat                   Windows launcher
├── requirements.txt            Root dependencies for Hugging Face Spaces
├── .github/workflows/ci.yml    GitHub Actions CI (pytest + JS syntax check)
├── backend/
│   ├── glass_gpt/              PyTorch GPT-2 model (KV cache, Top-p, rep penalty), downloader, explainer
│   ├── app/                    FastAPI server, SSE streaming, schemas, and thread-safe model service
│   ├── scripts/                CLI generation and Hugging Face equivalence test
│   └── tests/                  Automated unit & FastAPI integration tests (pytest)
├── frontend/                   Apple Liquid Glass Bento web app (HTML/CSS/ES modules)
├── docs/                       Technical walkthroughs & PROJECT_GUIDE.md
└── notebooks/                  Original Colab prototype
```

## Verification & Tests

Run the automated unit & API test suite:

```bash
cd backend
pytest -v
```

Verify exact numerical parity against Hugging Face's official `GPT2LMHeadModel` (requires the downloaded GPT-2 weights):

```bash
cd backend
python -m scripts.verify
```

## Documentation

- [Project & Interview Guide](docs/PROJECT_GUIDE.md) — complete file-by-file breakdown, diagrams, and interview Q&A
- [How It Works](docs/HOW_IT_WORKS.md) — step-by-step math and tensor shapes
- [Architecture Page Guide](docs/ARCHITECTURE_PAGE.md) — guide to the 8-step inspector
- [Backend Guide](backend/README.md) & [Frontend Guide](frontend/README.md)

## Credits

GPT-2 was created by OpenAI (*Language Models are Unsupervised Multitask Learners*, Radford et al., 2019). Pretrained weights and tokenizer files are fetched at runtime from [`openai-community/gpt2`](https://huggingface.co/openai-community/gpt2).
