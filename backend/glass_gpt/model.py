"""Glass-GPT: a from-scratch GPT-2 implementation with KV caching and introspection."""

import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

PastKV = tuple[torch.Tensor, torch.Tensor]


def default_device() -> str:
    """Pick the best available compute device (or honor GLASS_DEVICE)."""
    if forced := os.environ.get("GLASS_DEVICE"):
        return forced
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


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


class GPT2Attention(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_pdrop = config.attn_pdrop
        self.resid_dropout = nn.Dropout(config.resid_pdrop)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: PastKV | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, PastKV]:
        b, t, _ = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=-1)
        # (b, t, n_embd) -> (b, n_head, t, head_dim)
        q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        dropout_p = self.attn_pdrop if self.training else 0.0
        if past_kv is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout_p)
        elif t == 1:
            # Single newly appended token attends to all cached + current keys.
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False, dropout_p=dropout_p)
        else:
            kv_len = k.size(2)
            past_len = kv_len - t
            q_pos = torch.arange(past_len, kv_len, device=x.device)[:, None]
            k_pos = torch.arange(kv_len, device=x.device)[None, :]
            mask = k_pos <= q_pos
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p)

        y = y.transpose(1, 2).contiguous().view(b, t, self.n_embd)
        out = self.resid_dropout(self.c_proj(y))
        if use_cache:
            return out, (k, v)
        return out


class GPT2MLP(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, config.inner_dim)
        # GPT-2 was trained with the tanh approximation ("gelu_new").
        self.act = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(config.inner_dim, config.n_embd)
        self.dropout = nn.Dropout(config.resid_pdrop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(self.act(self.c_fc(x))))


class GPT2Block(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.attn = GPT2Attention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.mlp = GPT2MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: PastKV | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, PastKV]:
        if use_cache:
            attn_out, present_kv = self.attn(self.ln_1(x), past_kv=past_kv, use_cache=True)
            x = x + attn_out
            x = x + self.mlp(self.ln_2(x))
            return x, present_kv
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GlassGPT2(nn.Module):
    """Full GPT-2 language model: embeddings -> N blocks -> ln_f -> tied LM head."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.n_positions, config.n_embd)
        self.drop = nn.Dropout(config.embd_pdrop)
        self.h = nn.ModuleList(GPT2Block(config) for _ in range(config.n_layer))
        self.ln_f = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # weight tying, as in GPT-2

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: list[PastKV] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[PastKV]]:
        _, t = input_ids.shape
        past_len = past_key_values[0][0].size(2) if past_key_values is not None else 0
        if past_len + t > self.config.n_positions:
            raise ValueError(
                f"Sequence length {past_len + t} exceeds maximum {self.config.n_positions}"
            )
        pos = torch.arange(past_len, past_len + t, device=input_ids.device)
        x = self.drop(self.wte(input_ids) + self.wpe(pos))

        presents: list[PastKV] = []
        for i, block in enumerate(self.h):
            layer_past = past_key_values[i] if past_key_values is not None else None
            if use_cache:
                x, present = block(x, past_kv=layer_past, use_cache=True)
                presents.append(present)
            else:
                x = block(x)

        logits = self.lm_head(self.ln_f(x))  # (b, t, vocab_size)
        if use_cache:
            return logits, presents
        return logits

    def num_parameters(self) -> int:
        # Tied weights are counted once by parameters().
        return sum(p.numel() for p in self.parameters())

    @classmethod
    def from_pretrained(cls, model_dir: str | Path, device: str | None = None) -> "GlassGPT2":
        device = device or default_device()
        model_dir = Path(model_dir)
        config = GPT2Config.from_json(model_dir / "config.json")
        model = cls(config)
        checkpoint = load_file(str(model_dir / "model.safetensors"), device="cpu")
        # HF stores keys with or without a "transformer." prefix depending on export.
        checkpoint = {k.removeprefix("transformer."): v for k, v in checkpoint.items()}

        # HF GPT-2 uses Conv1D, which stores weights as (in, out); nn.Linear wants (out, in).
        conv1d = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
        own_state = model.state_dict()
        loaded = set()
        with torch.no_grad():
            for key, tensor in checkpoint.items():
                if key not in own_state:
                    continue  # e.g. legacy "h.N.attn.bias" mask buffers
                if key.endswith(conv1d):
                    tensor = tensor.t()
                if own_state[key].shape != tensor.shape:
                    raise ValueError(
                        f"Shape mismatch for {key}: {tuple(tensor.shape)} vs {tuple(own_state[key].shape)}"
                    )
                own_state[key].copy_(tensor)
                loaded.add(key)

        missing = set(own_state) - loaded - {"lm_head.weight"}  # tied to wte.weight
        if missing:
            raise KeyError(f"Weights missing from checkpoint: {sorted(missing)}")

        return model.to(device).eval()

    @staticmethod
    def _apply_repetition_penalty(
        logits: torch.Tensor, seen_ids: torch.Tensor, penalty: float
    ) -> torch.Tensor:
        """Penalize already-seen tokens: divide positive logits, multiply negative logits."""
        if penalty == 1.0:
            return logits
        out = logits.clone()
        for b in range(out.size(0)):
            unique = seen_ids[b].unique()
            scores = out[b, unique]
            out[b, unique] = torch.where(scores < 0, scores * penalty, scores / penalty)
        return out

    @staticmethod
    def _sample_token(
        logits: torch.Tensor,
        seen_ids: torch.Tensor,
        temperature: float,
        top_k: int | None,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
    ) -> tuple[torch.Tensor, float, list[tuple[int, float]]]:
        """Sample next token and return (token_id, raw_probability, top3_alternatives)."""
        raw_probs = F.softmax(logits, dim=-1)
        top_vals, top_ids = raw_probs[0].topk(3)
        alts = list(zip(top_ids.tolist(), top_vals.tolist()))

        filtered = GlassGPT2._apply_repetition_penalty(logits, seen_ids, repetition_penalty)
        if temperature == 0:
            next_id = filtered.argmax(dim=-1, keepdim=True)
        else:
            scaled = filtered / temperature
            if top_k is not None:
                kth = torch.topk(scaled, min(top_k, scaled.size(-1))).values[:, [-1]]
                scaled = scaled.masked_fill(scaled < kth, float("-inf"))
            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                # Keep the first token that pushes cumulative probability over top_p.
                drop = (torch.cumsum(sorted_probs, dim=-1) - sorted_probs) >= top_p
                sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
                scaled = torch.full_like(scaled, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
            next_id = torch.multinomial(F.softmax(scaled, dim=-1), num_samples=1)

        chosen_prob = raw_probs[0, next_id[0, 0]].item()
        return next_id, chosen_prob, alts

    def generate_stream_detailed(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int | None = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        eos_token_id: int | None = None,
        use_cache: bool = True,
    ) -> Iterator[tuple[torch.Tensor, float, list[tuple[int, float]]]]:
        """Yield (next_id, raw_probability, top3_alternatives) token by token."""
        past_key_values: list[PastKV] | None = None
        next_id: torch.Tensor | None = None

        for _ in range(max_new_tokens):
            with torch.no_grad():
                can_step_cached = (
                    use_cache
                    and past_key_values is not None
                    and next_id is not None
                    and past_key_values[0][0].size(2) < self.config.n_positions
                )
                if can_step_cached:
                    logits_all, past_key_values = self(
                        next_id, past_key_values=past_key_values, use_cache=True
                    )
                else:
                    context = input_ids[:, -self.config.n_positions:]
                    if use_cache:
                        logits_all, past_key_values = self(context, use_cache=True)
                    else:
                        logits_all = self(context, use_cache=False)

                next_id, chosen_prob, alts = self._sample_token(
                    logits_all[:, -1, :],
                    input_ids,
                    temperature,
                    top_k,
                    top_p,
                    repetition_penalty,
                )

            input_ids = torch.cat([input_ids, next_id], dim=1)
            yield next_id, chosen_prob, alts
            if eos_token_id is not None and (next_id == eos_token_id).all():
                break

    def generate_stream(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int | None = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        eos_token_id: int | None = None,
        use_cache: bool = True,
    ) -> Iterator[torch.Tensor]:
        """Yield each new token id (shape (B, 1)) as soon as it is chosen."""
        for next_id, _, _ in self.generate_stream_detailed(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_token_id=eos_token_id,
            use_cache=use_cache,
        ):
            yield next_id

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int | None = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        eos_token_id: int | None = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Return the prompt plus all generated tokens, shape (B, T + new)."""
        new_ids = list(
            self.generate_stream(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                eos_token_id=eos_token_id,
                use_cache=use_cache,
            )
        )
        if not new_ids:
            return input_ids
        return torch.cat([input_ids, *new_ids], dim=1)

    @torch.no_grad()
    def next_token_probs(self, input_ids: torch.Tensor, k: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the top-k (probabilities, token ids) for the token after input_ids[0]."""
        context = input_ids[:, -self.config.n_positions:]
        probs = F.softmax(self(context)[0, -1, :], dim=-1)
        return probs.topk(k)
