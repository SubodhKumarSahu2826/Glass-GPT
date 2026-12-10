"""Fetch the GPT-2 Small checkpoint once and reuse it locally."""

import os
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL_ID = "openai-community/gpt2"
REQUIRED_FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
]
DEFAULT_DIR = Path(__file__).resolve().parent.parent / "models" / "gpt2-124m"


def get_model_dir(model_dir: str | Path | None = None) -> Path:
    """Return a directory containing a complete GPT-2 checkpoint, downloading it if needed.

    Resolution order: explicit argument, GLASS_MODEL_DIR env var, ./models/gpt2-124m.
    """
    path = Path(model_dir or os.environ.get("GLASS_MODEL_DIR") or DEFAULT_DIR)
    if not all((path / f).is_file() for f in REQUIRED_FILES):
        print(f"Downloading {MODEL_ID} to {path} ...")
        snapshot_download(
            repo_id=MODEL_ID,
            local_dir=str(path),
            allow_patterns=REQUIRED_FILES,
        )
    missing = [f for f in REQUIRED_FILES if not (path / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing model files in {path}: {missing}")
    return path
