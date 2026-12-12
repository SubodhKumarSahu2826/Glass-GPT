"""Generate text with Glass-GPT from the command line.

Run from the backend/ folder:
    python -m scripts.generate "Once upon a time" --max-new-tokens 60 --temperature 0.8
"""

import argparse

import torch
from transformers import GPT2TokenizerFast

from glass_gpt import GlassGPT2
from glass_gpt.download import get_model_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt")
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=0.8, help="0 = greedy")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-cache", action="store_true", help="disable KV cache")
    parser.add_argument("--model-dir", default=None)
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dir = get_model_dir(args.model_dir)
    tokenizer = GPT2TokenizerFast.from_pretrained(model_dir)
    model = GlassGPT2.from_pretrained(model_dir, device=device)

    ids = tokenizer(args.prompt, return_tensors="pt").input_ids.to(device)
    out = model.generate(
        ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=not args.no_cache,
    )
    print(tokenizer.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
