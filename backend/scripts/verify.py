"""Check that GlassGPT2 (both cached and uncached) produces the same logits as Hugging Face's GPT2LMHeadModel.

Run from the backend/ folder:
    python -m scripts.verify
"""

import argparse

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from glass_gpt import GlassGPT2
from glass_gpt.download import get_model_dir

PROMPTS = [
    "Hello, my name is Glass-GPT and I am",
    "The capital of France is",
    "In 1905, Albert Einstein published a paper on",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--atol", type=float, default=1e-3)
    args = parser.parse_args()

    torch.manual_seed(0)
    model_dir = get_model_dir(args.model_dir)
    tokenizer = GPT2TokenizerFast.from_pretrained(model_dir)

    ours = GlassGPT2.from_pretrained(model_dir)
    reference = GPT2LMHeadModel.from_pretrained(model_dir, attn_implementation="eager").eval()

    n_ours = ours.num_parameters()
    n_ref = sum(p.numel() for p in reference.parameters())
    print(f"Parameters  ours={n_ours:,}  reference={n_ref:,}")
    assert n_ours == n_ref, "Parameter counts differ"

    worst = 0.0
    for prompt in PROMPTS:
        ids = tokenizer(prompt, return_tensors="pt").input_ids
        with torch.no_grad():
            a = ours(ids)
            b = reference(ids).logits
        diff = (a - b).abs().max().item()
        same_next = torch.equal(a[:, -1].argmax(-1), b[:, -1].argmax(-1))
        worst = max(worst, diff)
        print(f"max |Δlogit| = {diff:.2e}  same next token: {same_next}  | {prompt!r}")
        assert same_next, "Next-token predictions differ"

    # Greedy generation must match token-for-token both with and without KV cache.
    ids = tokenizer(PROMPTS[0], return_tensors="pt").input_ids
    out_cached = ours.generate(ids, max_new_tokens=20, temperature=0, use_cache=True)
    out_uncached = ours.generate(ids, max_new_tokens=20, temperature=0, use_cache=False)
    out_ref = reference.generate(
        ids, max_new_tokens=20, do_sample=False, pad_token_id=tokenizer.eos_token_id
    )
    gen_match = torch.equal(out_cached, out_ref) and torch.equal(out_uncached, out_ref)
    print(f"Greedy generation identical (KV cached & uncached): {gen_match}")
    print("  ->", tokenizer.decode(out_cached[0]))

    assert worst < args.atol, f"Logit difference {worst:.2e} exceeds tolerance {args.atol}"
    assert gen_match, "Greedy generations differ"
    print("\nGlass-GPT matches Hugging Face GPT-2. PASS")


if __name__ == "__main__":
    main()
