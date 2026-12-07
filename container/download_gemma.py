#!/usr/bin/env python3
"""Download the Gemma rApp model into the Hugging Face cache volume (first run only).

The model is gated: HF_TOKEN must belong to an account that accepted the Gemma license on
https://huggingface.co/google/gemma-4-E2B-it. The revision is pinned to the snapshot the shipped
TD3 weights were trained with. The rApp loads with local_files_only=true, which resolves
refs/main, so refs/main is pointed at the pinned revision.
"""
import os
import sys
from pathlib import Path

REPO = "google/gemma-4-E2B-it"
REVISION = os.environ.get("GEMMA_REVISION", "70af34e20bd4b7a91f0de6b22675850c43922a03")
FILES = [
    "config.json", "generation_config.json", "processor_config.json", "chat_template.jinja",
    "tokenizer.json", "tokenizer_config.json", "model.safetensors", "README.md", ".gitattributes",
]


def repo_dir() -> Path:
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub")
    return hub / ("models--" + REPO.replace("/", "--"))


def present() -> bool:
    snap = repo_dir() / "snapshots" / REVISION
    ref = repo_dir() / "refs" / "main"
    return (snap / "model.safetensors").exists() and (snap / "config.json").exists() \
        and ref.exists() and ref.read_text().strip() == REVISION


def main() -> int:
    if "--check" in sys.argv:
        return 0 if present() else 1
    if present():
        print(f"Gemma {REPO}@{REVISION[:8]} already in the cache: {repo_dir()}")
        return 0
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        print("HF_TOKEN is not set. Create a read token at https://huggingface.co/settings/tokens with an "
              f"account that accepted the license of {REPO}, put HF_TOKEN=... into .env, and retry.",
              file=sys.stderr)
        return 2
    from huggingface_hub import snapshot_download

    print(f"downloading {REPO}@{REVISION[:8]} (~10 GB) ...", flush=True)
    path = snapshot_download(REPO, revision=REVISION, allow_patterns=FILES, token=token)
    ref = repo_dir() / "refs" / "main"
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(REVISION)
    print(f"Gemma ready: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
