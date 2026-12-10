# How Glass-GPT Works

A complete walkthrough of the code in [glass_gpt/model.py](../backend/glass_gpt/model.py): what each piece
does, **why** it exists, and the exact tensor shapes flowing through it.

All numbers below are real, measured from this model on the prompt `"The future of AI is"`.

> For the file layout, see [backend](../backend/README.md) and [frontend](../frontend/README.md).

**Notation:** `B` = batch size (number of sequences), `T` = sequence length (number of tokens),
`C` = 768 (embedding size), `H` = 12 (attention heads), `D` = 64 (size per head, `C / H`),
`V` = 50,257 (vocabulary size).

---

## Contents

0. [Why GPT-2 Small and not another model?](#0-why-gpt-2-small-and-not-another-model)
1. [The big picture](#1-the-big-picture)
2. [Step 1. Tokenization: text → numbers](#2-step-1-tokenization-text--numbers)
3. [Step 2. Configuration](#3-step-2-configuration)
4. [Step 3. Embeddings: numbers → vectors](#4-step-3-embeddings-numbers--vectors)
5. [Step 4. The Transformer block](#5-step-4-the-transformer-block)
6. [Step 4a. Causal self-attention](#6-step-4a-causal-self-attention)
7. [Step 4b. The MLP (feed-forward network)](#7-step-4b-the-mlp-feed-forward-network)
8. [Step 5. Final LayerNorm and LM head](#8-step-5-final-layernorm-and-lm-head)
9. [Step 6. Generating text](#9-step-6-generating-text)
10. [Loading the pretrained weights](#10-loading-the-pretrained-weights)
11. [Where the 124,439,808 parameters live](#11-where-the-124439808-parameters-live)
12. [How we know it is correct](#12-how-we-know-it-is-correct)
13. [Training mode vs. inference mode](#13-training-mode-vs-inference-mode)
14. [Known limitations](#14-known-limitations)
15. [The web app: from button click to streamed words](#15-the-web-app-from-button-click-to-streamed-words)

---

## 0. Why GPT-2 Small and not another model?

The goal of Glass-GPT is to **understand a language model by building it by hand**, then prove
the hand-built version is correct. That goal sets five requirements, and GPT-2 Small (124M) is
the model that meets all of them.

### The five requirements

| # | Requirement | Why it matters for this project |
|---|---|---|
| 1 | **It must generate text** | We want a model that writes, not one that only classifies or fills in blanks. |
| 2 | **It must run on a normal PC / free Colab** | This machine has no GPU (`torch.cuda.is_available() == False`). |
| 3 | **Its architecture must be simple enough to write by hand** | Every extra component is more code to get exactly right. |
| 4 | **Its pretrained weights must be freely downloadable** | No sign-up, no license approval, no payment. |
| 5 | **There must be an official reference to compare against** | Otherwise we can't prove our code is correct (`verify.py`). |

### How the alternatives compare

| Model | Type | Params | fp32 memory | Generates text? | Extra components vs. GPT-2 | Weights access | Fails requirement |
|---|---|---|---|---|---|---|---|
| **GPT-2 Small** ✅ | Decoder-only | 124M | ~0.5 GB | Yes | none (the baseline) | Open, MIT license | n/a |
| BERT-base | Encoder-only | 110M | ~0.4 GB | **No**: predicts masked words, sees both directions | Bidirectional attention, segment embeddings, pooler | Open | 1 |
| T5-small | Encoder–decoder | 60M | ~0.25 GB | Yes, but as input→output translation | Separate encoder + decoder, cross-attention, relative position bias | Open | 3 |
| GPT-2 XL | Decoder-only | 1.5B | ~6 GB | Yes | None (same design, bigger) | Open | 2 (slow on CPU) |
| TinyLlama | Decoder-only | 1.1B | ~4.4 GB | Yes | RoPE, RMSNorm, SwiGLU, grouped-query attention | Open | 2, 3 |
| Llama 2 7B | Decoder-only | 7B | ~28 GB | Yes | RoPE, RMSNorm, SwiGLU, (GQA in larger sizes) | **Gated**: must accept Meta's license | 2, 3, 4 |
| GPT-3 / GPT-4 | Decoder-only | 175B+ | n/a | Yes | n/a | **Not released**: API only | 2, 4, 5 |

### Why "decoder-only" is the right family

There are three Transformer families. Only one is built for "continue this text":

```mermaid
flowchart LR
    subgraph E["Encoder-only (BERT)"]
        e1["sees ALL words<br/>both directions"] --> e2["understands /<br/>classifies text"]
    end
    subgraph ED["Encoder–decoder (T5)"]
        d1["encoder reads input"] --> d2["decoder writes<br/>a separate output"]
    end
    subgraph D["Decoder-only (GPT-2, LLaMA, GPT-4)"]
        g1["sees only PAST words<br/>(causal mask)"] --> g2["predicts the<br/>next word, forever"]
    end
```

Decoder-only is the design behind the major modern open and published chatbots (GPT-3/4,
LLaMA, Mistral). Learning it means learning the foundation of all of them.

### Why GPT-2 specifically, not a newer decoder like LLaMA

Modern decoders are GPT-2 plus a handful of upgrades. Building GPT-2 first teaches the core;
each upgrade is then a small, separate change:

| Part | GPT-2 (what we built) | LLaMA-style upgrade | Why the upgrade exists |
|---|---|---|---|
| Position info | Learned table `wpe` (max 1,024) | RoPE (rotates Q and K) | Handles longer and unseen lengths |
| Normalization | LayerNorm (mean + variance) | RMSNorm (variance only) | Slightly cheaper, equally stable |
| MLP | Linear → GELU → Linear | SwiGLU (3 matrices, gated) | Better quality per parameter |
| Attention | 12 full heads | Grouped-query attention | Smaller KV cache, faster generation |
| Biases | In every Linear | Removed | Fewer parameters, no quality loss |
| Output layer | Tied to `wte` | Often separate | More capacity at large scale |

So GPT-2 is **the smallest complete version of the architecture that runs today's LLMs**.

### Why the *Small* (124M) size

| Size | Params | Layers × width | fp32 memory | CPU speed (rough) |
|---|---|---|---|---|
| **Small** ✅ | 124M | 12 × 768 | ~0.5 GB | Interactive |
| Medium | 355M | 24 × 1024 | ~1.4 GB | Usable |
| Large | 774M | 36 × 1280 | ~3.1 GB | Slow |
| XL | 1.5B | 48 × 1600 | ~6.2 GB | Very slow |

The **code is identical for all four**: only `config.json` changes. Small is chosen because
it runs fast on this CPU while everything learned applies to the bigger ones.

### Summary

```mermaid
flowchart TD
    G["Goal: build an LLM by hand and prove it's correct"] --> R1{"Generates text?"}
    R1 -- "no" --> X1["BERT ✗"]
    R1 -- "yes" --> R2{"Simple enough to<br/>write by hand?"}
    R2 -- "no" --> X2["T5, TinyLlama, LLaMA ✗"]
    R2 -- "yes" --> R3{"Weights free and<br/>open?"}
    R3 -- "no" --> X3["GPT-3 / GPT-4 ✗"]
    R3 -- "yes" --> R4{"Runs on CPU?"}
    R4 -- "no" --> X4["GPT-2 Large / XL ✗"]
    R4 -- "yes" --> OK["GPT-2 Small ✅<br/>+ official HF reference for verify.py"]
```

---

## 1. The big picture

GPT-2 does **one thing**: given some tokens, it outputs a score for every possible next token.
Text generation is just doing that in a loop.

```mermaid
flowchart TD
    A["Text<br/>'The future of AI is'"] --> B["Tokenizer (BPE)"]
    B --> C["Token ids [464, 2003, 286, 9552, 318]<br/>shape (1, 5)"]
    C --> D["Token embedding wte<br/>+ Position embedding wpe"]
    D --> E["x: (1, 5, 768)"]
    E --> F["Transformer Block 0"]
    F --> G["Block 1 … Block 10"]
    G --> H["Transformer Block 11"]
    H --> I["Final LayerNorm ln_f"]
    I --> J["LM head (shares weights with wte)"]
    J --> K["Logits: (1, 5, 50257)"]
    K --> L["Take last position → pick next token"]
    L --> M["Append token, repeat"]
    M -.-> C
```

The same in code: `GlassGPT2.forward` ([model.py:110](../backend/glass_gpt/model.py#L110)):

```python
pos = torch.arange(t)                              # [0, 1, 2, 3, 4]
x = self.drop(self.wte(input_ids) + self.wpe(pos)) # (B, T, 768)
for block in self.h:                               # 12 blocks
    x = block(x)                                   # shape never changes
return self.lm_head(self.ln_f(x))                  # (B, T, 50257)
```

**Shape journey for our 5-token prompt:**

```
input_ids     (1, 5)            integers in [0, 50256]
embeddings    (1, 5, 768)       one 768-dim vector per token
block 0..11   (1, 5, 768)       same shape in, same shape out, ×12
ln_f          (1, 5, 768)
logits        (1, 5, 50257)     a score for every vocab word, at every position
```

---

## 2. Step 1. Tokenization: text → numbers

**What:** Neural networks work with numbers, so text is split into **tokens** and each token
is replaced by its id. GPT-2 uses **byte-level BPE** (Byte Pair Encoding).

**Who does it:** `GPT2TokenizerFast` from `transformers`, using `vocab.json` + `merges.txt`.
(This is the one part not written by us.)

**Real example:**

| Text | Tokens | Ids |
|---|---|---|
| `The future of AI is` | `The` `Ġfuture` `Ġof` `ĠAI` `Ġis` | `464 2003 286 9552 318` |
| `The capital of France is` | `The` `Ġcapital` `Ġof` `ĠFrance` `Ġis` | `464 3139 286 4881 318` |

- `Ġ` means "this token starts with a space". Spaces are part of tokens, not separators.
- Common words become one token; less common words split into subword pieces.

**Why BPE?** A word-level vocabulary can't handle new words; a character-level one makes
sequences very long. BPE is in between: 50,257 tokens cover any input (it falls back to raw
bytes), while common text stays short (~4 characters per token on average).

**Special token:** `<|endoftext|>` = id **50256**. `generate.py` stops when the model emits it.

**The code** ([generate.py](../backend/scripts/generate.py)):

```python
tokenizer = GPT2TokenizerFast.from_pretrained(model_dir)          # reads vocab.json + merges.txt
ids = tokenizer(args.prompt, return_tensors="pt").input_ids       # "The future of AI is" -> tensor([[464, 2003, 286, 9552, 318]])
...
print(tokenizer.decode(out[0], skip_special_tokens=True))         # ids -> text again
```

- `return_tensors="pt"` returns a PyTorch tensor of shape `(1, T)`: the batch dimension `1`
  is added because the model always expects a batch.
- `decode` is the reverse mapping; `skip_special_tokens=True` hides `<|endoftext|>`.

---

## 3. Step 2. Configuration

`GPT2Config` ([model.py:15](../backend/glass_gpt/model.py#L15)) holds the architecture sizes, read from
`config.json` by `GPT2Config.from_json` so nothing is hard-coded.

| Field | Value | Meaning |
|---|---|---|
| `vocab_size` | 50,257 | Number of distinct tokens |
| `n_positions` | 1,024 | Longest sequence the model can see |
| `n_embd` | 768 | Size of each token's vector (`C`) |
| `n_layer` | 12 | Number of Transformer blocks |
| `n_head` | 12 | Attention heads per block (`H`) |
| `inner_dim` | 3,072 | MLP hidden size (`4 × 768`, since `n_inner` is null) |
| `layer_norm_epsilon` | 1e-5 | Small number to avoid division by zero in LayerNorm |
| `embd_pdrop`, `attn_pdrop`, `resid_pdrop` | 0.1 | Dropout rates (only active in training) |

**Why a config object?** The same code can build any GPT-2 size (Medium = 24 layers / 1024 dim,
etc.) just by changing `config.json`.

**The code** ([model.py:14–36](../backend/glass_gpt/model.py#L14)):

```python
@dataclass
class GPT2Config:
    vocab_size: int = 50257
    n_positions: int = 1024
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    n_inner: int | None = None  # None -> 4 * n_embd
    layer_norm_epsilon: float = 1e-5
    embd_pdrop: float = 0.1
    attn_pdrop: float = 0.1
    resid_pdrop: float = 0.1

    @property
    def inner_dim(self) -> int:
        return self.n_inner or 4 * self.n_embd

    @classmethod
    def from_json(cls, path: str | Path) -> "GPT2Config":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        fields = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in raw.items() if k in fields})
```

| Line | What it does | Why |
|---|---|---|
| `@dataclass` | Auto-generates `__init__`, so `GPT2Config(n_layer=24)` just works | Less boilerplate |
| Default values | GPT-2 Small's sizes | The model can be built even without a `config.json` |
| `inner_dim` property | Returns 3,072 when `n_inner` is `null` in the JSON | GPT-2's file leaves it null and means "4 × n_embd" |
| `from_json` filter `if k in fields` | Keeps only keys we know | `config.json` has 22 keys, some unknown to us (e.g. `task_specific_params`), that would crash `__init__` |

---

## 4. Step 3. Embeddings: numbers → vectors

Code: [model.py:102–104](../backend/glass_gpt/model.py#L102) and the first lines of `forward`.

```mermaid
flowchart LR
    ids["input_ids<br/>(1, 5)"] --> wte["wte: Embedding(50257, 768)<br/>row lookup"]
    pos["positions [0,1,2,3,4]<br/>(5,)"] --> wpe["wpe: Embedding(1024, 768)<br/>row lookup"]
    wte --> tv["token vectors<br/>(1, 5, 768)"]
    wpe --> pv["position vectors<br/>(5, 768)"]
    tv --> add(("+"))
    pv --> add
    add --> drop["Dropout(0.1)<br/>(off in eval)"]
    drop --> x["x: (1, 5, 768)"]
```

**The code** ([model.py:102–104](../backend/glass_gpt/model.py#L102) and [model.py:110–117](../backend/glass_gpt/model.py#L110)):

```python
# in __init__
self.wte = nn.Embedding(config.vocab_size, config.n_embd)    # 50257 × 768 table
self.wpe = nn.Embedding(config.n_positions, config.n_embd)   # 1024 × 768 table
self.drop = nn.Dropout(config.embd_pdrop)

# in forward
_, t = input_ids.shape                                       # t = 5
if t > self.config.n_positions:                              # guard: only 1024 position rows exist
    raise ValueError(...)
pos = torch.arange(t, device=input_ids.device)               # tensor([0, 1, 2, 3, 4])
x = self.drop(self.wte(input_ids) + self.wpe(pos))           # (1,5,768) + (5,768) -> (1,5,768)
```

- `nn.Embedding` is just a lookup table: `wte(input_ids)` returns row `input_ids[i]` for every i.
- `device=input_ids.device` creates the positions on the same device (CPU/GPU) as the input,
  otherwise PyTorch raises a device-mismatch error.
- `(1,5,768) + (5,768)` works by **broadcasting**: the same 5 position vectors are added to
  every sequence in the batch.

**Token embedding `wte`**: a table of 50,257 rows × 768 numbers. Token id `2003` ("Ġfuture")
simply selects row 2003. Training placed tokens with similar meaning near each other in this
768-dimensional space.

**Position embedding `wpe`**: a table of 1,024 rows × 768. Row 0 is added to the 1st token,
row 1 to the 2nd, etc.

**Why positions?** Attention (next section) treats its inputs as an unordered set. Without
`wpe`, "dog bites man" and "man bites dog" would look identical. Adding a position vector
gives every token a sense of *where* it is. GPT-2 **learns** these vectors (rather than using
fixed sine waves like the original Transformer).

**Why add instead of concatenate?** Adding keeps the size at 768 and works just as well in
practice: the network learns to use different directions for "what" and "where".

**Hard limit:** there are only 1,024 position rows, so `forward` raises a `ValueError` if
`T > 1024` ([model.py:112](../backend/glass_gpt/model.py#L112)).

---

## 5. Step 4. The Transformer block

Code: `GPT2Block` ([model.py:82](../backend/glass_gpt/model.py#L82)). GPT-2 stacks **12 identical blocks**
(identical structure, different weights).

```mermaid
flowchart TD
    xin["x (B, T, 768)"] --> ln1["LayerNorm ln_1"]
    ln1 --> attn["Causal Self-Attention"]
    attn --> add1(("+"))
    xin -- "residual (skip) connection" --> add1
    add1 --> x2["x (B, T, 768)"]
    x2 --> ln2["LayerNorm ln_2"]
    ln2 --> mlp["MLP 768 → 3072 → 768"]
    mlp --> add2(("+"))
    x2 -- "residual (skip) connection" --> add2
    add2 --> xout["x (B, T, 768)"]
```

```python
def forward(self, x):
    x = x + self.attn(self.ln_1(x))   # tokens exchange information
    x = x + self.mlp(self.ln_2(x))    # each token processes its own information
    return x
```

**Two sub-layers, two jobs:**
- **Attention** = *communication*: each token gathers information from earlier tokens.
- **MLP** = *computation*: each token transforms what it gathered, independently.

**Why the residual `x + …`?** Each sub-layer only adds a *correction* to `x` instead of
replacing it. This "residual stream" lets gradients flow straight through all 12 blocks during
training, which is what makes deep networks trainable. If a block has nothing useful to add,
it can output ≈0 and pass `x` through unchanged.

**Why LayerNorm *before* each sub-layer ("pre-norm")?** LayerNorm rescales each token's 768
numbers to mean 0 and variance 1, then applies a learned scale (`weight`) and shift (`bias`):

```
LayerNorm(v) = (v − mean(v)) / sqrt(var(v) + 1e-5) × weight + bias
```

It keeps values in a stable range so they don't explode or vanish across 12 blocks. GPT-2
normalizes the *input* of each sub-layer (pre-norm), which is more stable than the original
Transformer's post-norm, and it's why a final `ln_f` is needed at the end (section 8).

---

## 6. Step 4a. Causal self-attention

Code: `GPT2Attention` ([model.py:39](../backend/glass_gpt/model.py#L39)). This is the heart of the model.

### The idea

For every token, attention asks: **"Which earlier tokens are relevant to me, and what should
I take from them?"** For "is" in "The future of AI is", the model might attend strongly to
"AI" and "future" to decide what comes next.

Each token produces three vectors:
- **Query (Q)**: "what am I looking for?"
- **Key (K)**: "what do I contain?"
- **Value (V)**: "what will I hand over if someone attends to me?"

Relevance of token *j* to token *i* = dot product `Q_i · K_j`. High score → token *i* takes
more of `V_j`.

### Step by step with shapes (B=1, T=5)

```mermaid
flowchart TD
    x["x (1, 5, 768)"] --> cattn["c_attn: Linear(768 → 2304)<br/>one matmul makes Q, K, V together"]
    cattn --> split["split into 3 × (1, 5, 768)"]
    split --> Q["Q"]
    split --> K["K"]
    split --> V["V"]
    Q --> hq["view + transpose<br/>(1, 12, 5, 64)"]
    K --> hk["(1, 12, 5, 64)"]
    V --> hv["(1, 12, 5, 64)"]
    hq --> sc["scores = Q · Kᵀ / √64<br/>(1, 12, 5, 5)"]
    hk --> sc
    sc --> mask["causal mask:<br/>future positions → −∞"]
    mask --> sm["softmax over last dim<br/>each row sums to 1"]
    sm --> wv["weights · V<br/>(1, 12, 5, 64)"]
    hv --> wv
    wv --> merge["transpose + view<br/>merge heads → (1, 5, 768)"]
    merge --> cproj["c_proj: Linear(768 → 768)"]
    cproj --> rd["resid_dropout"]
    rd --> out["out (1, 5, 768)"]
```

**The layers it owns** (`__init__`):

```python
if config.n_embd % config.n_head != 0:                       # 768 must split evenly into heads
    raise ValueError("n_embd must be divisible by n_head")
self.n_head = config.n_head                                  # 12
self.n_embd = config.n_embd                                  # 768
self.head_dim = config.n_embd // config.n_head               # 64
self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)    # 768 -> 2304 (Q, K, V)
self.c_proj = nn.Linear(config.n_embd, config.n_embd)        # 768 -> 768
self.attn_pdrop = config.attn_pdrop                          # dropout on attention weights
self.resid_dropout = nn.Dropout(config.resid_pdrop)
```

**What it does** (`forward`, simplified from [model.py:52](../backend/glass_gpt/model.py#L52) with numbers
substituted):

```python
q, k, v = self.c_attn(x).split(768, dim=-1)                 # 3 × (B, T, 768)
q = q.view(B, T, 12, 64).transpose(1, 2)                   # (B, 12, T, 64)
k = k.view(B, T, 12, 64).transpose(1, 2)
v = v.view(B, T, 12, 64).transpose(1, 2)
y = F.scaled_dot_product_attention(q, k, v, is_causal=True) # (B, 12, T, 64)
y = y.transpose(1, 2).contiguous().view(B, T, 768)          # merge heads
return self.resid_dropout(self.c_proj(y))
```

| Line | Why |
|---|---|
| `.split(768, dim=-1)` | `c_attn` outputs 2304 numbers per token; the first 768 are Q, next 768 K, last 768 V. |
| `.view(B, T, 12, 64)` | Reinterprets each 768-vector as 12 heads × 64 dims. No data is moved. |
| `.transpose(1, 2)` | Moves heads before tokens → `(B, 12, T, 64)`, so all 12 heads run as one batched matmul. |
| `dropout_p=self.attn_pdrop if self.training else 0.0` | (in the real code) dropout only while training. |
| `.contiguous()` | `transpose` only changes how memory is read; `view` needs a real contiguous layout, so we copy once. |
| `.view(B, T, 768)` | Glues the 12 heads' 64-dim outputs back into one 768-vector per token. |

`F.scaled_dot_product_attention(..., is_causal=True)` is PyTorch's fused version of exactly:

```
scores  = (Q @ Kᵀ) / sqrt(64)            # (B, 12, T, T)
scores  = scores.masked_fill(future, -inf)
weights = softmax(scores, dim=-1)
y       = weights @ V                     # (B, 12, T, 64)
```

### The causal mask (T = 5)

A token may only look at itself and tokens **before** it. `✓` = allowed, `✗` = set to −∞
(becomes probability 0 after softmax):

```
                 attends to →   The  future  of   AI   is
  token ↓  The                   ✓     ✗     ✗    ✗    ✗
           future                ✓     ✓     ✗    ✗    ✗
           of                    ✓     ✓     ✓    ✗    ✗
           AI                    ✓     ✓     ✓    ✓    ✗
           is                    ✓     ✓     ✓    ✓    ✓
```

**Why causal?** GPT-2 is trained to predict the next token. If position 3 could see position
4, it could just copy the answer. The mask forces every position to predict using only the
past, which is also the only information available at generation time.

### Why these design choices

| Choice | Reason |
|---|---|
| **12 heads of 64 dims** instead of 1 head of 768 | Each head can learn a different relationship (e.g. one tracks the previous word, one tracks the subject, one tracks quotes). Same total cost as one big head. |
| **Divide by √64 = 8** | Dot products of 64-dim vectors grow large; without scaling, softmax becomes nearly one-hot and gradients vanish. |
| **One `c_attn` Linear for Q, K, V** | One big matrix multiply is faster than three small ones. Matches GPT-2's checkpoint layout (`c_attn.weight` is 768 × 2304). |
| **`c_proj` after merging heads** | Mixes the 12 heads' outputs back into one 768-dim vector. |
| **`F.scaled_dot_product_attention`** | Same math as the manual version in `untitled0.py`, but fused (less memory, faster; uses FlashAttention on supported GPUs). |

---

## 7. Step 4b. The MLP (feed-forward network)

Code: `GPT2MLP` ([model.py:69](../backend/glass_gpt/model.py#L69)).

```mermaid
flowchart LR
    x["x (B, T, 768)"] --> fc["c_fc: Linear 768 → 3072"]
    fc --> g["GELU (tanh approximation)"]
    g --> pr["c_proj: Linear 3072 → 768"]
    pr --> d["Dropout(0.1)"]
    d --> o["(B, T, 768)"]
```

**The code:**

```python
class GPT2MLP(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, config.inner_dim)    # 768 -> 3072
        # GPT-2 was trained with the tanh approximation ("gelu_new").
        self.act = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(config.inner_dim, config.n_embd)  # 3072 -> 768
        self.dropout = nn.Dropout(config.resid_pdrop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(self.act(self.c_fc(x))))
```

`nn.Linear` only acts on the **last** dimension, so a `(B, T, 768)` input is processed as
`B × T` independent 768-vectors: this is what makes the MLP per-token.

**What:** Applied to each token **separately** (no mixing between positions). It expands each
768-vector to 3,072 numbers, applies a non-linearity, and compresses back to 768.

**Why:** Attention only takes weighted averages, so it is mostly linear. The MLP provides the
non-linear "thinking". Research suggests MLP layers store much of the model's factual
knowledge (e.g. "Paris" after "capital of France"). **Two-thirds of each block's parameters
live here.**

**Why 4× wider (3,072)?** A wider hidden layer gives more capacity; 4× is the standard
Transformer ratio.

**Why GELU with `approximate="tanh"`?**

```
GELU_tanh(x) = 0.5 · x · (1 + tanh( √(2/π) · (x + 0.044715 · x³) ))
```

GELU is a smooth version of ReLU (it lets small negative values through slightly). GPT-2 was
**trained** with this tanh approximation (`"gelu_new"` in `config.json`). Using the exact GELU
(`nn.GELU()` default, as `untitled0.py` did) gives slightly wrong outputs, because the weights
were tuned for the tanh version. This was the bug fixed in [model.py:74](../backend/glass_gpt/model.py#L74).

---

## 8. Step 5. Final LayerNorm and LM head

Code: [model.py:106–108](../backend/glass_gpt/model.py#L106).

```mermaid
flowchart LR
    x["x after block 11<br/>(1, 5, 768)"] --> lnf["ln_f: LayerNorm"]
    lnf --> head["lm_head: x · wteᵀ<br/>(768 → 50257)"]
    head --> logits["logits (1, 5, 50257)"]
    wte[("wte.weight<br/>50257 × 768")] -. same tensor .-> head
```

**The code:**

```python
# in __init__
self.ln_f = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)   # 768 -> 50257
self.lm_head.weight = self.wte.weight                                     # weight tying

# in forward
return self.lm_head(self.ln_f(x))                                         # (B, T, 50257)
```

`self.lm_head.weight = self.wte.weight` doesn't copy: both names now point to **the same
tensor** (`m.lm_head.weight is m.wte.weight` → `True`). Any training update to one changes the
other. `bias=False` because GPT-2's output layer has no bias.

**`ln_f`**: because blocks use pre-norm, the residual stream after block 11 was never
normalized. `ln_f` does that before the final projection.

**`lm_head`**: turns each 768-vector into 50,257 scores (**logits**), one per vocabulary token.
Higher = more likely to come next.

**Weight tying** (`self.lm_head.weight = self.wte.weight`): the output layer **reuses the input
embedding table**. Score for token *k* = dot product of the final vector with token *k*'s
embedding: "how similar is my prediction to token *k*?"

Why tie?
- Saves 50,257 × 768 = **38,597,376 parameters** (31% of the model).
- GPT-2 was trained this way, so the checkpoint has no separate `lm_head` weight.
- Input and output meanings of a token stay consistent.

**Real output** for `"The future of AI is"`: the last position's logits through softmax:

| Rank | Next token | Probability | Raw logit |
|---|---|---|---|
| 1 | ` uncertain` | 6.13% | −111.08 |
| 2 | ` in` | 5.86% | −111.13 |
| 3 | ` not` | 4.51% | −111.39 |
| 4 | ` a` | 4.03% | −111.50 |
| 5 | ` still` | 3.64% | −111.60 |

Logits being large negative numbers is normal: softmax only cares about the **differences**
between them, so `softmax(z) = softmax(z + constant)`.

**Why logits at every position, not just the last?** During *training*, all 5 positions are
predicted at once (position 0 predicts token 1, position 1 predicts token 2, …), which is very
efficient. During *generation* we only need the last one.

---

## 9. Step 6. Generating text

Code: `GlassGPT2.generate_stream` ([model.py:158](../backend/glass_gpt/model.py#L158)) and
`GlassGPT2.generate` ([model.py:187](../backend/glass_gpt/model.py#L187)).

```mermaid
flowchart TD
    S["input_ids (1, T)"] --> C["crop to last 1024 tokens"]
    C --> F["forward → logits (1, T, 50257)"]
    F --> L["take last row: logits[:, -1, :]<br/>(1, 50257)"]
    L --> Q{temperature == 0?}
    Q -- yes --> G["argmax<br/>(greedy)"]
    Q -- no --> T["logits / temperature"]
    T --> K["top-k: keep k highest,<br/>others → −∞"]
    K --> P["softmax → probabilities"]
    P --> M["torch.multinomial<br/>sample 1 token"]
    G --> A["append to input_ids"]
    M --> A
    A --> E{"EOS (50256) or<br/>max_new_tokens reached?"}
    E -- no --> C
    E -- yes --> R["return all ids → tokenizer.decode"]
```

**The code:**

```python
def generate_stream(self, input_ids, max_new_tokens=50, temperature=1.0, top_k=50, eos_token_id=None):
    for _ in range(max_new_tokens):
        with torch.no_grad():
            context = input_ids[:, -self.config.n_positions:]       # 1. keep only last 1024 tokens
            logits = self(context)[:, -1, :]                         # 2. run model, keep LAST position -> (B, 50257)
            if temperature == 0:
                next_id = logits.argmax(dim=-1, keepdim=True)        # 3a. greedy: highest score
            else:
                logits = logits / temperature                        # 3b. sharpen / flatten
                if top_k is not None:
                    kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]   # k-th best score
                    logits = logits.masked_fill(logits < kth, float("-inf"))           # drop the rest
                next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)  # random draw by probability
        input_ids = torch.cat([input_ids, next_id], dim=1)           # 4. append -> (B, T+1)
        yield next_id                                                # 5. hand the token out immediately
        if eos_token_id is not None and (next_id == eos_token_id).all():
            break                                                    # 6. stop at <|endoftext|>

def generate(self, input_ids, max_new_tokens=50, temperature=1.0, top_k=50, eos_token_id=None):
    new_ids = list(self.generate_stream(input_ids, max_new_tokens, temperature, top_k, eos_token_id))
    return torch.cat([input_ids, *new_ids], dim=1)                   # prompt + all new tokens
```

`generate_stream` is a Python **generator**: `yield` hands out each token the moment it is
chosen, then pauses until the caller asks for the next one. The website uses this to show text
word by word; `generate` just collects everything for the command-line script and `verify.py`.

| Line | Why |
|---|---|
| `input_ids[:, -1024:]` | `wpe` has 1,024 rows; longer input would crash `forward`. |
| `[:, -1, :]` | Only the last position's prediction is the *next* token. |
| `keepdim=True` | Keeps shape `(B, 1)` so `torch.cat` can append it. |
| `.values[:, [-1]]` | `topk` returns scores sorted high→low; `[-1]` is the k-th one (the cut-off). The list `[-1]` keeps a column shape `(B, 1)` for broadcasting. |
| `masked_fill(..., -inf)` | `softmax(−∞) = 0`, so cut tokens can never be drawn. |
| `torch.multinomial` | Draws one token with probability = its softmax value (a weighted dice roll). |
| `.all()` | With a batch, stop only when every sequence produced EOS. |

**Decoding knobs:**

| Knob | Effect | Why use it |
|---|---|---|
| `temperature = 0` | Always pick the most likely token (greedy). Deterministic. | Testing and reproducibility (used in `verify.py`). Tends to repeat itself. |
| `temperature < 1` (e.g. 0.8) | Divides logits → sharper distribution, safer choices. | Coherent but varied text. |
| `temperature > 1` | Flatter distribution, more random. | Creative / surprising output. |
| `top_k = 50` | Only the 50 most likely tokens can be sampled. | Cuts off the long tail of nonsense tokens. |
| `eos_token_id` | Stop when `<|endoftext|>` is produced. | The model signals "document finished". |

**Example of greedy repetition** (from `verify.py`):
With `temperature = 0`, greedy decoding often enters a repetitive loop (e.g., repeating `"I am a student at the University of Tokyo..."`). Sampling (`temperature = 0.8`) avoids this.

**`torch.no_grad()`**: generation never trains, so PyTorch skips recording operations for
backpropagation; this saves memory and time. It is a `with` block inside the loop (not a
decorator) so it is active exactly while the model runs, even when the generator is paused.

---

## 10. Loading the pretrained weights

Code: `GlassGPT2.from_pretrained` ([model.py:127](../backend/glass_gpt/model.py#L127)).

```mermaid
flowchart TD
    A["config.json"] --> B["GPT2Config.from_json"]
    B --> C["GlassGPT2(config)<br/>random weights"]
    D["model.safetensors<br/>160 tensors"] --> E["load_file → dict name → tensor"]
    E --> F["strip optional 'transformer.' prefix"]
    F --> G{"name exists in our model?"}
    G -- "no (12 × h.N.attn.bias mask buffers)" --> SK["skip"]
    G -- yes --> H{"Conv1D weight?<br/>c_attn / c_proj / c_fc"}
    H -- yes --> T["transpose .t()"]
    H -- no --> N["as is"]
    T --> I{"shape matches?"}
    N --> I
    I -- no --> X["raise ValueError"]
    I -- yes --> J["copy into our parameter"]
    J --> K{"any of our weights<br/>not filled?<br/>(except tied lm_head)"}
    K -- yes --> Y["raise KeyError"]
    K -- no --> Z[".to(device).eval()"]
```

**The code:**

```python
@classmethod
def from_pretrained(cls, model_dir, device="cpu"):
    model_dir = Path(model_dir)
    config = GPT2Config.from_json(model_dir / "config.json")
    model = cls(config)                                              # 1. build with random weights
    checkpoint = load_file(str(model_dir / "model.safetensors"), device="cpu")   # 2. {name: tensor}
    checkpoint = {k.removeprefix("transformer."): v for k, v in checkpoint.items()}

    conv1d = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
    own_state = model.state_dict()                                   # 3. {name: our tensor}
    loaded = set()
    with torch.no_grad():                                            # copying is not training
        for key, tensor in checkpoint.items():
            if key not in own_state:
                continue                                             # skip h.N.attn.bias masks
            if key.endswith(conv1d):
                tensor = tensor.t()                                  # Conv1D (in,out) -> Linear (out,in)
            if own_state[key].shape != tensor.shape:
                raise ValueError(f"Shape mismatch for {key}: ...")
            own_state[key].copy_(tensor)                             # 4. overwrite in place
            loaded.add(key)

    missing = set(own_state) - loaded - {"lm_head.weight"}          # lm_head is tied to wte
    if missing:
        raise KeyError(f"Weights missing from checkpoint: {sorted(missing)}")
    return model.to(device).eval()                                   # 5. move + inference mode
```

| Line | Why |
|---|---|
| `@classmethod` | Lets you write `GlassGPT2.from_pretrained(path)`: it builds and returns a new model. |
| `removeprefix("transformer.")` | Some GPT-2 exports name keys `transformer.h.0...`; this one doesn't. Handles both. |
| `model.state_dict()` | A dict of every parameter **by reference**, so `copy_` writes straight into the model. |
| `torch.no_grad()` | In-place writes into parameters that require gradients are otherwise an error. |
| `key.endswith(conv1d)` | `str.endswith` accepts a tuple: true if it ends with any of the four names. |
| shape check | Catches a wrong config (e.g. Medium weights with Small config) with a clear message. |
| `missing` check | Guarantees no layer silently keeps random weights. |

**Where the folder comes from** is decided in [glass_gpt/download.py](../backend/glass_gpt/download.py):

```python
def get_model_dir(model_dir=None) -> Path:
    path = Path(model_dir or os.environ.get("GLASS_MODEL_DIR") or DEFAULT_DIR)
    if not all((path / f).is_file() for f in REQUIRED_FILES):        # anything missing?
        snapshot_download(repo_id=MODEL_ID, local_dir=str(path),
                          allow_patterns=REQUIRED_FILES)              # fetch only the 6 files we need
    missing = [f for f in REQUIRED_FILES if not (path / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing model files in {path}: {missing}")
    return path
```

`allow_patterns` skips the other formats in the Hugging Face repo (TensorFlow, Flax, ONNX…),
which would otherwise add over a gigabyte. Downloading happens once; later runs find the files
and skip it.

**Why the names line up:** our attribute names (`wte`, `wpe`, `h`, `ln_1`, `attn.c_attn`,
`mlp.c_fc`, `ln_f`, …) were chosen to match GPT-2's checkpoint, so `state_dict()` keys like
`h.3.attn.c_attn.weight` match the file directly. No renaming table needed.

**Why transpose 4 kinds of weights?** OpenAI's original code used a `Conv1D` layer that stores
weights as `(in_features, out_features)`. PyTorch's `nn.Linear` stores `(out_features,
in_features)`:

| Checkpoint tensor | Shape in file | Shape in our `nn.Linear` |
|---|---|---|
| `h.N.attn.c_attn.weight` | (768, 2304) | (2304, 768) |
| `h.N.attn.c_proj.weight` | (768, 768) | (768, 768), square but still must be transposed |
| `h.N.mlp.c_fc.weight` | (768, 3072) | (3072, 768) |
| `h.N.mlp.c_proj.weight` | (3072, 768) | (768, 3072) |

The square `c_proj` case is why we transpose by **name**, not by checking shapes: a shape
check can't catch a transposed square matrix.

**Why skip `h.N.attn.bias`?** Despite the name, it isn't a learned bias: it's the old
precomputed 1024×1024 causal mask. We don't need it because `is_causal=True` builds the mask
on the fly.

**Why safetensors?** It's a plain, memory-mappable tensor format. Unlike PyTorch `.bin`
(pickle) files, loading it cannot execute arbitrary code.

---

## 11. Where the 124,439,808 parameters live

**Per block (×12):**

| Layer | Weight | Bias | Total |
|---|---|---|---|
| `ln_1` | 768 | 768 | 1,536 |
| `attn.c_attn` | 768 × 2304 = 1,769,472 | 2,304 | 1,771,776 |
| `attn.c_proj` | 768 × 768 = 589,824 | 768 | 590,592 |
| `ln_2` | 768 | 768 | 1,536 |
| `mlp.c_fc` | 768 × 3072 = 2,359,296 | 3,072 | 2,362,368 |
| `mlp.c_proj` | 3072 × 768 = 2,359,296 | 768 | 2,360,064 |
| **Block total** | | | **7,087,872** |

**Whole model:**

| Component | Parameters | Share |
|---|---|---|
| `wte` token embedding (also the LM head) | 50,257 × 768 = 38,597,376 | 31.0% |
| `wpe` position embedding | 1,024 × 768 = 786,432 | 0.6% |
| 12 blocks | 12 × 7,087,872 = 85,054,464 | 68.4% |
| `ln_f` | 1,536 | <0.01% |
| **Total** | **124,439,808** | 100% |

At 4 bytes per float32 that's ≈ 498 MB → the 548 MB `model.safetensors` (the extra is the 12
skipped 1024×1024 mask buffers + header).

```mermaid
pie title Parameter share
    "Token embedding / LM head" : 38597376
    "Attention (12 blocks)" : 28348416
    "MLP (12 blocks)" : 56669184
    "Position embedding" : 786432
    "LayerNorms" : 38400
```

---

## 12. How we know it is correct

[verify.py](../backend/scripts/verify.py) loads **both** our model and Hugging Face's official
`GPT2LMHeadModel` from the same files and compares them:

```mermaid
flowchart LR
    W[("same checkpoint")] --> O["GlassGPT2<br/>(ours)"]
    W --> R["GPT2LMHeadModel<br/>(Hugging Face)"]
    P["3 prompts"] --> O
    P --> R
    O --> CMP{"compare"}
    R --> CMP
    CMP --> R1["param count equal"]
    CMP --> R2["max logit diff < 1e-3"]
    CMP --> R3["same next-token prediction"]
    CMP --> R4["20-token greedy output identical"]
```

**The core of the test** ([verify.py](../backend/scripts/verify.py)):

```python
ours = GlassGPT2.from_pretrained(model_dir)
reference = GPT2LMHeadModel.from_pretrained(model_dir, attn_implementation="eager").eval()

for prompt in PROMPTS:
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        a = ours(ids)                                   # our logits
        b = reference(ids).logits                       # Hugging Face logits
    diff = (a - b).abs().max().item()                   # worst single-number difference
    same_next = torch.equal(a[:, -1].argmax(-1), b[:, -1].argmax(-1))
    assert same_next

out_ours = ours.generate(ids, max_new_tokens=20, temperature=0)
out_ref  = reference.generate(ids, max_new_tokens=20, do_sample=False, pad_token_id=tokenizer.eos_token_id)
assert torch.equal(out_ours, out_ref)                   # every generated token identical
```

`attn_implementation="eager"` makes Hugging Face use plain step-by-step attention, a clean
reference to compare our fused version against.

**Last run (CPU):**

```
Parameters  ours=124,439,808  reference=124,439,808
max |Δlogit| = 4.58e-05  same next token: True  | 'Hello, my name is Glass-GPT and I am'
max |Δlogit| = 6.87e-05  same next token: True  | 'The capital of France is'
max |Δlogit| = 5.34e-05  same next token: True  | 'In 1905, Albert Einstein published a paper on'
Greedy generation identical: True
Glass-GPT matches Hugging Face GPT-2. PASS
```

The ~5e-5 differences are float32 rounding from doing the same math in a different order
(e.g. fused attention). Anything structurally wrong (a missing transpose, the wrong GELU, a
missing `ln_f`) produces differences of 0.1 to 10+ and fails the test.

---

## 13. Training mode vs. inference mode

| | `model.train()` | `model.eval()` (default after `from_pretrained`) |
|---|---|---|
| Dropout (embedding, attention, residual, MLP) | Active: randomly zeroes 10% of values | Off: everything passes through |
| Output for same input | Changes each run | Deterministic |
| Used for | Fine-tuning / training | Generation, verification |

**The code:**

```python
model = GlassGPT2.from_pretrained(model_dir)   # already in eval mode (.eval() at the end)
model.train()                                  # switch dropout ON (for fine-tuning)
model.eval()                                   # switch dropout OFF again
print(model.training)                          # False after eval()
```

`.train()` / `.eval()` set `self.training` on every sub-module; `nn.Dropout` and our
`dropout_p=self.attn_pdrop if self.training else 0.0` read that flag.

**Why dropout exists:** during training, randomly removing information forces the network not
to rely on any single neuron, which reduces overfitting. At inference it's turned off so the
model uses everything it learned.

---

## 14. Known limitations

| Limitation | Effect | Possible fix |
|---|---|---|
| **No KV cache** | Each new token re-runs the whole sequence through all 12 blocks, so generating *n* tokens costs O(n²). Fine for short outputs, slow for long ones. | Cache each block's K and V and only process the newest token. |
| **Max 1,024 tokens of context** | `generate` keeps only the last 1,024 tokens; earlier text is forgotten. | Inherent to GPT-2's `wpe` table. |
| **Tokenizer from `transformers`** | Not written from scratch. | Implement byte-level BPE using `vocab.json` + `merges.txt`. |
| **Pretrained, not trained by us** | The knowledge is OpenAI's (2019 web text). | Fine-tune or train a smaller model from scratch. |
| **float32 only** | ~500 MB in memory. | `model.half()` / `bfloat16` on GPU halves memory. |

---

## 15. The web app: from button click to streamed words

The model is wrapped in a small website. The **backend** (Python, FastAPI) runs the model;
the **frontend** (HTML/CSS/JavaScript in the browser) only shows things and sends requests.
They talk over HTTP using JSON. File layout: [backend](../backend/README.md), [frontend](../frontend/README.md).

### What happens when you press "Generate"

```mermaid
sequenceDiagram
    actor U as You
    participant A as app.js
    participant P as api.js
    participant R as routes.py
    participant W as worker thread
    participant S as model_service.py
    participant M as GlassGPT2

    U->>A: click Generate
    A->>A: readSettings() from the form
    A->>P: generateStream(params)
    P->>R: POST /api/generate/stream (JSON)
    R->>R: Pydantic checks the JSON (schemas.py)
    R->>W: start thread
    W->>S: stream_events(req, stop)
    S->>S: take lock, set seed, tokenize prompt
    loop each new token
        S->>M: generate_stream() next step
        M-->>S: next token id
        S->>S: decode all new ids, find new text
        S-->>W: {"type":"token","text":" bright"}
        W-->>R: queue
        R-->>P: data: {"type":"token",...}
        P-->>A: onToken(" bright")
        A-->>U: text appears
    end
    S-->>R: {"type":"done", new_tokens, seconds, tokens_per_second}
    R-->>P: data: {"type":"done",...}
    P-->>A: stats
    A-->>U: "60 tokens · 4.43s · 13.54 tokens/s"
```

### The API

| Method + path | Request body | Response | Used for |
|---|---|---|---|
| `GET /api/health` | n/a | `{status, model_loaded}` | Page waits for this before enabling buttons |
| `GET /api/model` | n/a | Name, parameters, layers, heads, … | "Model" card |
| `POST /api/generate/stream` | `{prompt, max_new_tokens, temperature, top_k, seed}` | Server-Sent Events stream | Generate button (live text) |
| `POST /api/generate` | same | `{completion, new_tokens, seconds, tokens_per_second}` | Scripts / other programs (whole answer at once) |
| `POST /api/next-token` | `{prompt, k}` | `{tokens, candidates}` | "Look inside" panel |

FastAPI also generates interactive API docs at **http://127.0.0.1:8000/docs**.

### Why each design choice

| Choice | Where | Why |
|---|---|---|
| **Model loaded once at startup** | `main.py` → `lifespan` | Loading takes ~2 s and ~0.5 GB. Doing it per request would be far too slow. |
| **Pydantic schemas** | `schemas.py` | Bad input (empty prompt, temperature 5) is rejected with a clear 422 error before touching the model. Limits (300 tokens, 4000 chars) stop one request from hogging the CPU. |
| **A lock around the model** | `model_service.py` | Generation keeps the CPU fully busy and uses a global random seed. Requests take turns so seeds stay repeatable and one user can't slow another down mid-generation. |
| **Server-Sent Events (SSE)** | `routes.py`, `api.js` | Sends each token the moment it exists, so you see words appear instead of waiting ~4 s for everything. Simpler than WebSockets for one-way server→browser data. |
| **Background thread + queue** | `routes.py` → `worker()` | The model is normal blocking Python code. Running it in a thread keeps the server free to answer other requests; the queue passes tokens safely back to the async web code. |
| **Stop = close the connection** | `app.js` → `controller.abort()` | When the browser disconnects, `routes.py` sets `stop`, the loop ends after the current token and the lock is released. Tested: a new request is served within 0.2 s of pressing Stop. |
| **Decode all new tokens together** | `model_service.py` | One emoji can be split across several tokens (🍕 is 3 tokens). Decoding a token alone gives `�`, so we decode the whole generated part each time and only send the newly finished characters. |
| **`textContent`, never `innerHTML`** | `ui.js` | Model output is shown as plain text, so generated `<script>` text can't run in the page. |
| **Frontend served by the backend** | `main.py` → `StaticFiles` | One command, one address, no CORS problems, no Node/npm build step. |
| **Bound to 127.0.0.1** | `config.py` | Only this computer can reach the server by default. |