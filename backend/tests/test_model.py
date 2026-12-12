"""Unit tests for GlassGPT2 architecture, KV cache, sampling, and explain()."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from glass_gpt import GPT2Config, GlassGPT2
from glass_gpt.explain import explain


def _tiny_model() -> GlassGPT2:
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=64, n_positions=32, n_embd=32, n_layer=2, n_head=4)
    return GlassGPT2(cfg).eval()


def test_weight_tying_and_shape() -> None:
    model = _tiny_model()
    assert model.lm_head.weight is model.wte.weight
    logits = model(torch.tensor([[1, 4, 9]]))
    assert logits.shape == (1, 3, 64)


def test_kv_cache_matches_uncached_generation() -> None:
    model = _tiny_model()
    ids = torch.tensor([[2, 5, 11, 7]])
    cached = model.generate(ids, max_new_tokens=8, temperature=0, use_cache=True)
    uncached = model.generate(ids, max_new_tokens=8, temperature=0, use_cache=False)
    assert torch.equal(cached, uncached)


def test_repetition_penalty_and_top_p() -> None:
    logits = torch.tensor([[2.0, -2.0, 1.0]])
    seen = torch.tensor([[0, 1]])
    penalized = GlassGPT2._apply_repetition_penalty(logits, seen, penalty=2.0)
    assert torch.allclose(penalized, torch.tensor([[1.0, -4.0, 1.0]]))

    torch.manual_seed(0)
    skewed = torch.tensor([[12.0, 0.0, -10.0, -10.0]])
    next_id, _, _ = GlassGPT2._sample_token(
        skewed, torch.tensor([[3]]), temperature=1.0, top_k=None, top_p=0.5
    )
    assert next_id.item() == 0


def test_explain_returns_all_heads_and_matches_forward() -> None:
    model = _tiny_model()
    ids = torch.tensor([[1, 6, 3, 9]])
    record = explain(model, ids, top_k=5, dims=8)

    assert len(record["layers"]) == 2
    heads = record["layers"][0]["attention_heads"]
    assert len(heads) == 4
    assert heads[0][0][1] == 0.0  # causal mask blocks future tokens

    with torch.no_grad():
        expected_top = model(ids)[0, -1].argmax().item()
    assert record["prediction"][0][0] == expected_top
