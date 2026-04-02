#!/usr/bin/env python3
"""Download Qwen3-8B-4bit base model from mlx-community for QLoRA training."""

from huggingface_hub import snapshot_download
from pathlib import Path

MODEL_ID = "mlx-community/Qwen3-8B-4bit"
OUTPUT_DIR = Path(__file__).parent / "base-model"


def main():
    print("=" * 60)
    print("Downloading base model for LoRA fine-tuning")
    print("=" * 60)
    print(f"\nModel:  {MODEL_ID}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"\nThis is ~4.6 GB, may take a few minutes...\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=str(OUTPUT_DIR),
        local_dir_use_symlinks=False,
    )

    print(f"\nDone! Model saved to {OUTPUT_DIR}")

    # Verify key files exist
    expected = ["config.json", "tokenizer.json", "tokenizer_config.json"]
    for f in expected:
        path = OUTPUT_DIR / f
        if path.exists():
            print(f"  OK: {f}")
        else:
            print(f"  MISSING: {f}")


if __name__ == "__main__":
    main()
