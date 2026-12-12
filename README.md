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
  <img src="frontend/img/logo.svg" width="128" alt="Glass-GPT prismatic lens logo">
</p>

<h1 align="center">Glass-GPT</h1>

<p align="center">
  GPT-2 Small rebuilt from scratch in PyTorch, wrapped in an Obsidian Glass / Frosted Quartz studio for live generation and transparent neural inspection.
</p>

<p align="center">
  <a href="#getting-started">Getting started</a> ·
  <a href="#features">Features</a> ·
  <a href="#architecture-explorer">Architecture</a> ·
  <a href="#learn">Learn</a> ·
  <a href="#under-the-hood">Under the hood</a>
</p>

## About the project

**Glass-GPT** implements the full GPT-2 Small (124M parameter) transformer decoder from scratch in PyTorch—including embeddings, 12 causal multi-head self-attention blocks with **KV caching**, GELU (`tanh`) MLPs, layer normalization, and tied LM head weights—and loads OpenAI's official pretrained weights (`openai-community/gpt2`).

Everything runs locally on your CPU or GPU with zero Node/npm build steps.

## Getting started

You need Python 3.10 or newer, ~3 GB of disk space, and ~2 GB of free RAM.

```bash
cd Glass-GPT
python run.py
```

The first run installs any missing Python dependencies and downloads the GPT-2 Small checkpoint (~550 MB) from Hugging Face. Subsequent runs start in ~2 seconds and open `http://127.0.0.1:8000` automatically.

See [HOW_TO_RUN.md](HOW_TO_RUN.md) for troubleshooting and environment variables (`GLASS_HOST`, `GLASS_PORT`, `GLASS_MODEL_DIR`).

## Features

### Studio (`index.html`)
- **Prompt & Sampling Presets**: One-click prompt chips (*Story*, *Code*, *Facts*, *Poetry*, *Reasoning*) and sampling modes (*Precise*, *Balanced*, *Creative*).
- **KV Cache Toggle + Live Speedometer**: Switch between `O(n)` KV-cached decoding and `O(n²)` full recomputation while watching live `tok/s` throughput.
- **Confidence Token Highlighting**: Color-codes generated tokens by model confidence and shows exact probability + top-3 alternatives on hover.
- **Look Inside Sidebar**: Live BPE token breakdown and clickable next-token probability bars.
- **Compare A/B Mode**: Run two decoding configurations side-by-side on the same prompt.
- **Interactive Branch Tree**: Explore top-5 candidate continuations as a clickable multi-step tree and send any path back to Studio.
- **History & Export**: Local generation history drawer plus 1-click Copy, Export `.md`, and Export `.json`.
- **Obsidian Glass / Frosted Quartz Themes**: Switch between dark glassmorphism and light frosted glass anytime.

### Architecture Explorer (`architecture.html`)
- Traces a single prediction across 8 stages: tokenization, token/position embeddings, 12 transformer blocks, final LayerNorm, LM head logits, and probabilities.
- **Per-Head Attention Explorer**: Inspect the 12-head average or each individual attention head (`H1`–`H12`) in either Matrix heatmap or SVG Arcs view.
- **Logit Lens**: Watch the model's best guess sharpen block by block.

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

### Project structure

```text
Glass-GPT/
├── run.py              starts the FastAPI backend and serves the frontend
├── start.bat           Windows launcher
├── backend/
│   ├── glass_gpt/      PyTorch GPT-2 model (KV cache), downloader, and step explainer
│   ├── app/            FastAPI server, SSE streaming, schemas, and model service
│   └── scripts/        CLI generation and Hugging Face equivalence test
├── frontend/           Obsidian Glass / Frosted Quartz web app (HTML/CSS/ES modules)
├── docs/               technical walkthroughs
└── notebooks/          early Colab prototype
```

## Verification

Verify that `GlassGPT2` (both KV-cached and uncached) matches Hugging Face's official `GPT2LMHeadModel`:

```bash
cd backend
python -m scripts.verify
```

## Credits

GPT-2 was created by OpenAI (*Language Models are Unsupervised Multitask Learners*, Radford et al., 2019). Pretrained weights and tokenizer files are fetched at runtime from [`openai-community/gpt2`](https://huggingface.co/openai-community/gpt2).
