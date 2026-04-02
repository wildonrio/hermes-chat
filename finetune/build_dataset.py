#!/usr/bin/env python3
"""
Combine teacher traces + public datasets into train/valid/test splits.

- Teacher traces (~70-140 examples) go into both train and valid
- Public datasets (~16K) are shuffled and split 90/5/5
- Final output: data/train.jsonl, data/valid.jsonl, data/test.jsonl
"""

import json
import random
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
RANDOM_SEED = 42
TRAIN_RATIO = 0.90
VALID_RATIO = 0.05
TEST_RATIO = 0.05


def load_jsonl(path: Path) -> list[dict]:
    """Load a JSONL file into a list of dicts."""
    if not path.exists():
        print(f"  WARNING: {path} not found, skipping")
        return []
    examples = []
    with open(path) as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                examples.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"  WARNING: bad JSON at {path}:{line_num}: {e}")
    return examples


def validate_example(example: dict) -> bool:
    """Basic validation that an example has the required structure."""
    messages = example.get("messages", [])
    if len(messages) < 2:
        return False

    # Must have at least one user and one assistant message
    roles = [m.get("role") for m in messages]
    if "user" not in roles or "assistant" not in roles:
        return False

    # At least one assistant message should have tool_calls
    has_tool_call = any(
        m.get("role") == "assistant" and m.get("tool_calls")
        for m in messages
    )
    if not has_tool_call:
        return False

    return True


def main():
    print("=" * 60)
    print("Hermes LoRA — Build Training Dataset")
    print("=" * 60)

    # Load teacher traces (batch-generated)
    teacher_file = DATA_DIR / "teacher_traces.jsonl"
    print(f"\nLoading teacher traces from {teacher_file}...")
    teacher_data = load_jsonl(teacher_file)

    # Load live traces (captured during runtime escalation)
    live_file = DATA_DIR / "live_traces.jsonl"
    print(f"\nLoading live escalation traces from {live_file}...")
    live_data = load_jsonl(live_file)
    print(f"  Loaded: {len(live_data)} live traces")
    teacher_data.extend(live_data)
    print(f"  Loaded: {len(teacher_data)} examples")

    # Load public datasets
    public_file = DATA_DIR / "public_datasets.jsonl"
    print(f"\nLoading public datasets from {public_file}...")
    public_data = load_jsonl(public_file)
    print(f"  Loaded: {len(public_data)} examples")

    # Validate all examples
    print("\nValidating examples...")
    valid_teacher = [ex for ex in teacher_data if validate_example(ex)]
    valid_public = [ex for ex in public_data if validate_example(ex)]
    print(f"  Teacher: {len(valid_teacher)}/{len(teacher_data)} valid")
    print(f"  Public:  {len(valid_public)}/{len(public_data)} valid")

    if not valid_teacher and not valid_public:
        print("\nERROR: No valid examples found!")
        return

    # Split public data
    random.seed(RANDOM_SEED)
    random.shuffle(valid_public)

    n_public = len(valid_public)
    n_train = int(n_public * TRAIN_RATIO)
    n_valid = int(n_public * VALID_RATIO)
    # n_test = remainder

    public_train = valid_public[:n_train]
    public_valid = valid_public[n_train:n_train + n_valid]
    public_test = valid_public[n_train + n_valid:]

    # Split teacher data: 80% train, 10% valid, 10% test
    random.shuffle(valid_teacher)
    t_train_end = max(1, int(len(valid_teacher) * 0.8))
    t_valid_end = max(t_train_end + 1, int(len(valid_teacher) * 0.9))

    teacher_train = valid_teacher[:t_train_end]
    teacher_valid = valid_teacher[t_train_end:t_valid_end]
    teacher_test = valid_teacher[t_valid_end:]

    # Also put all teacher examples in train (they're high-value)
    teacher_in_train = valid_teacher.copy()

    # Combine
    train_data = teacher_in_train + public_train
    valid_data = teacher_valid + public_valid
    test_data = teacher_test + public_test

    # Final shuffle
    random.shuffle(train_data)
    random.shuffle(valid_data)
    random.shuffle(test_data)

    # Write splits
    for name, data in [("train", train_data), ("valid", valid_data), ("test", test_data)]:
        output_path = DATA_DIR / f"{name}.jsonl"
        with open(output_path, "w") as f:
            for example in data:
                f.write(json.dumps(example) + "\n")
        print(f"\n  {name}.jsonl: {len(data)} examples ({output_path.stat().st_size / 1024:.1f} KB)")

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Teacher traces:  {len(valid_teacher)} (all included in train)")
    print(f"Public data:     {len(valid_public)}")
    print(f"Train:           {len(train_data)}")
    print(f"Valid:           {len(valid_data)}")
    print(f"Test:            {len(test_data)}")
    print(f"Total:           {len(train_data) + len(valid_data) + len(test_data)}")
    print(f"\nOutput dir:      {DATA_DIR}")


if __name__ == "__main__":
    main()
