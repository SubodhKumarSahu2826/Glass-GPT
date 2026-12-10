"""Run GlassGPT2 step by step and record what happens at each stage.

Used by the Architecture and Learn pages to show how one next word is predicted:

    text → tokens → token embedding + position embedding → 12 transformer blocks
         → final LayerNorm → LM head → probabilities → next word

Nothing here changes the model. The forward pass is the same as `GlassGPT2.forward`;
we just stop after each stage to take notes, including all 12 attention heads per block.
"""

import math

import torch
import torch.nn.functional as F

from .model import GlassGPT2


def _round(t: torch.Tensor, digits: int = 4) -> list:
    """Tensor -> nested Python list with rounded floats (keeps the JSON compact)."""
    return torch.round(t * 10**digits).div(10**digits).tolist()


def _top(probs: torch.Tensor, k: int) -> list[tuple[int, float]]:
    values, ids = probs.topk(k)
    return list(zip(ids.tolist(), values.tolist()))


@torch.no_grad()
def explain(model: GlassGPT2, input_ids: torch.Tensor, top_k: int = 10,
            dims: int = 48, lens_k: int = 3) -> dict:
    """Return a record of every stage for a single sequence `input_ids` of shape (1, T)."""
    cfg = model.config
    _, T = input_ids.shape
    H, D = cfg.n_head, cfg.n_embd // cfg.n_head

    # ---- Step 2-4: embeddings -------------------------------------------------
    pos = torch.arange(T, device=input_ids.device)
    tok_emb = model.wte(input_ids)[0]            # (T, 768)
    pos_emb = model.wpe(pos)                     # (T, 768)
    x = (tok_emb + pos_emb).unsqueeze(0)         # (1, T, 768)

    # ---- Step 5: the 12 transformer blocks ------------------------------------
    causal = torch.ones(T, T, dtype=torch.bool, device=input_ids.device).tril()
    layers = []
    for i, block in enumerate(model.h):
        # Compute per-head attention weights explicitly so the UI can inspect all 12 heads.
        q, k, _ = block.attn.c_attn(block.ln_1(x)).split(cfg.n_embd, dim=-1)
        q = q.view(1, T, H, D).transpose(1, 2)
        k = k.view(1, T, H, D).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(D)          # (1, H, T, T)
        weights = scores.masked_fill(~causal, float("-inf")).softmax(dim=-1)
        attention_heads = weights[0]                                 # (H, T, T)
        attention = attention_heads.mean(dim=0)                      # (T, T) mean across heads

        x = block(x)                                                 # actual block pass

        # "Logit lens": what would the model predict if it stopped after this layer?
        lens_probs = F.softmax(model.lm_head(model.ln_f(x[:, -1])), dim=-1)[0]
        layers.append({
            "index": i,
            "attention": _round(attention, 3),
            "attention_heads": _round(attention_heads, 3),
            "hidden_norm": _round(x[0].norm(dim=-1), 1),
            "last_hidden": _round(x[0, -1, :dims]),
            "top": _top(lens_probs, lens_k),
        })

    # ---- Step 6-7: final LayerNorm -> LM head -> softmax -----------------------
    final_hidden = model.ln_f(x)[0, -1]                              # (768,)
    logits = model.lm_head(final_hidden)                             # (50257,)
    probs = F.softmax(logits, dim=-1)

    return {
        "dims_shown": dims,
        "token_embedding": _round(tok_emb[:, :dims]),
        "position_embedding": _round(pos_emb[:, :dims]),
        "combined_embedding": _round((tok_emb + pos_emb)[:, :dims]),
        "layers": layers,
        "final_hidden": _round(final_hidden[:dims]),
        "logit_range": [round(logits.min().item(), 2), round(logits.max().item(), 2)],
        "prediction": _top(probs, top_k),
    }
