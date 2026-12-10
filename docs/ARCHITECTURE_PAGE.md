# The Architecture Page

A separate page of the Glass-GPT website that follows one prompt through **every step of the
model** and shows how the next word is chosen. Everything on it is computed live by Glass-GPT.

Open it from the top bar: **Architecture** → http://127.0.0.1:8000/architecture.html

---

## 1. What you see

```mermaid
flowchart LR
    A["1 · Text → tokens"] --> B["2 · Token embedding"]
    B --> C["3 · Position embedding"]
    C --> D["4 · Add"]
    D --> E["5 · 12 transformer blocks"]
    E --> F["6 · Final norm"]
    F --> G["7 · LM head"]
    G --> H["8 · Probabilities"]
    H -- "pick a word, append, run again" --> A
```

The page has a prompt box, a strip of the 8 steps, and one section per step. When you press
**Run**, the steps light up one after another in the strip and appear below in order.

Example: prompt **"The capital of France is"**.

| Step | What it shows | How to read it |
|---|---|---|
| **1 · Text → tokens** | The prompt split into tokens, with each token's id. `The 464 · ·capital 3139 · ·of 286 · ·France 4881 · ·is 318` | `·` is a space. These ids are the only thing the model actually receives. |
| **2 · Token embedding** | One row of coloured cells per token: the token's 768 meaning-numbers (first 48 shown). | **Blue** = positive, **orange** = negative, stronger colour = bigger number. Hover a cell for its value. |
| **3 · Position embedding** | One row per position (`pos 0`, `pos 1`, …). | Same colours. Tells the model *where* each token is. |
| **4 · Add** | Token row + position row, added number by number. | This is what enters block 1. |
| **5 · 12 transformer blocks** | Two views (below). | The main part of the model. |
| **6 · Final norm** | The **last** token's vector after the final LayerNorm. | Only the last token is used to predict what comes next. |
| **7 · LM head** | `768 numbers → 50,257 scores (lowest -129.87, highest -100.25)` | One raw score (logit) for every possible next token. |
| **8 · Probabilities** | Top 10 next tokens with probabilities: ` the 8.5%`, ` now 4.8%`, ` a 4.6%`, … | Softmax turned the scores into percentages. Click one to add it. |

### Step 5 in detail

**Attention grid (left).** One square per pair of tokens.

```
                looks at →  The  capital  of  France  is
  token ↓  The               ■     ╱╱     ╱╱    ╱╱    ╱╱
           capital           ■     ■      ╱╱    ╱╱    ╱╱
           of                ■     ■      ■     ╱╱    ╱╱
           France            ■     ■      ■     ■     ╱╱
           is                ■     ■      ■     ■     ■
```

- Row = the token that is looking; column = the token it looks at.
- Darker = more attention (average of the block's 12 heads). Hover for the exact percentage.
- Striped squares are **masked**: a token can't look at tokens that come after it.
- Use the **slider** to pick a block (1–12), or **Play 1→12** to watch attention change block by block.

**Best guess after each block (right).** For each of the 12 blocks: the word the model would
choose if it stopped there, and how sure it is. For "The capital of France is":

| Block | 1 | 2–9 | 10 | 11 | 12 |
|---|---|---|---|---|---|
| Best guess | ` not` | ` now` | ` France` | ` France` | ` the` |
| Confidence | 33% | 27–69% | 62% | 24% | 8.5% |

This is how a prediction **forms**: early blocks guess common words, later blocks use the
context, and block 12's guess is the final answer (shown in **bold**). Hover a row to see its
top 3 guesses. (This technique is called the *logit lens*.)

---

## 2. Buttons

| Button | What it does |
|---|---|
| **Run** (or Enter) | Runs the prompt through all 8 steps |
| **Add top word** | Appends the most likely word to the prompt and runs again |
| **Auto-write 10** | Repeats "Add top word" 10 times so you can watch each prediction; press **Stop** to end early |
| Click a word in step 8 | Appends that word instead and runs again |
| **Play 1→12** | Steps the attention grid through all 12 blocks |

Limit: prompts up to **64 tokens** (the attention grid becomes unreadable beyond that).
Longer prompts show a message asking for a shorter one.

---

## 3. How it works

```mermaid
sequenceDiagram
    participant P as architecture.js (browser)
    participant R as routes.py
    participant S as model_service.py
    participant E as glass_gpt/explain.py
    participant M as GlassGPT2

    P->>R: POST /api/explain {prompt, top_k}
    R->>S: service.explain(req)
    S->>S: tokenize, check ≤ 64 tokens
    S->>E: explain(model, ids)
    E->>M: embeddings (wte, wpe)
    loop 12 blocks
        E->>E: attention weights computed by hand
        E->>M: block(x)
        E->>M: ln_f + lm_head on last token (best guess)
    end
    E->>M: final ln_f → lm_head → softmax
    E-->>S: record of every step
    S-->>P: JSON
    P->>P: draw all steps, reveal one by one
```

`explain.py` does **not** change the model. It runs the same forward pass as normal and stops
after each stage to take notes. Its final probabilities match the normal model output exactly
(checked: same top 10, max difference 3e-6). It takes about 0.1 s on CPU.

The attention weights are recomputed by hand because the real model uses PyTorch's fused
attention, which is faster but does not return the weights.

### Files

All Architecture-page code lives in its own files, so the rest of the project is unchanged.

| File | Part | Purpose |
|---|---|---|
| [backend/glass_gpt/explain.py](../backend/glass_gpt/explain.py) | Backend | `explain()`: runs the model step by step and records every stage |
| [backend/app/routes.py](../backend/app/routes.py) | Backend | `POST /api/explain` endpoint |
| [backend/app/schemas.py](../backend/app/schemas.py) | Backend | `ExplainRequest`, `ExplainResponse`, `LayerStep` |
| [backend/app/model_service.py](../backend/app/model_service.py) | Backend | `ModelService.explain()`: tokenizes, checks the 64-token limit, calls `explain()` |
| [backend/app/config.py](../backend/app/config.py) | Backend | `MAX_EXPLAIN_TOKENS = 64` |
| [frontend/architecture.html](../frontend/architecture.html) | Frontend | The page: prompt box, step strip, one section per step |
| [frontend/js/architecture.js](../frontend/js/architecture.js) | Frontend | Calls the API, draws each step, reveal animation, Auto-write, Play |
| [frontend/js/theme.js](../frontend/js/theme.js) | Frontend | Light / dark switch, shared with the main page |
| [frontend/css/style.css](../frontend/css/style.css) | Frontend | Section "Architecture page" at the end of the file |

### API: `POST /api/explain`

| Field | Type | Default | Allowed |
|---|---|---|---|
| `prompt` | string | required | 1–400 characters, at most 64 tokens |
| `top_k` | int | 10 | 1–20 |

| Response field | Step | Meaning |
|---|---|---|
| `tokens` | 1 | `[{id, text}]` for each token |
| `dims_shown` | 2–4 | How many of the 768 numbers are included (48) |
| `token_embedding`, `position_embedding`, `combined_embedding` | 2–4 | One row of 48 numbers per token |
| `layers[i].attention` | 5 | T × T attention weights in block i, averaged over 12 heads |
| `layers[i].top` | 5 | Best 3 guesses if the model stopped after block i |
| `layers[i].hidden_norm` | 5 | Size of each token's vector after block i |
| `layers[i].last_hidden` | 5 | Last token's first 48 numbers after block i (used by the Learn page) |
| `final_hidden` | 6 | Last token's vector after the final LayerNorm (48 numbers) |
| `logit_range` | 7 | Lowest and highest raw score |
| `prediction` | 8 | Top `top_k` next tokens with probabilities |

Errors: `422` for an empty prompt or more than 64 tokens; `503` while the model is loading.

Try it in the browser at http://127.0.0.1:8000/docs, or:

```bash
curl -X POST http://127.0.0.1:8000/api/explain -H "Content-Type: application/json" -d '{"prompt": "The capital of France is", "top_k": 3}'
```
