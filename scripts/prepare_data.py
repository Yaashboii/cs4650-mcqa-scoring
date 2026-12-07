"""Build the two evaluation sets for our project.

Samples 1,000 questions each from ARC-Challenge and MMLU (test splits) with a
fixed seed, and writes them in the format the mcqa-scoring repo expects:
    {"question": str, "choices": [str, ...], "answer": "A" | "B" | ...}
Extra fields (id, subject) are kept for analysis; the loader ignores them.

Each dataset goes in its own folder because the repo names result files after
the dataset's parent folder (results/<run>/<folder>/<model>/<scheme>.json).

Usage:
    python scripts/prepare_data.py            # writes data/arc_challenge/test_1000.jsonl, data/mmlu/test_1000.jsonl
    python scripts/prepare_data.py --n 200    # smaller sets for testing
"""

import argparse
import json
import random
import string
from pathlib import Path

from datasets import load_dataset

LETTERS = string.ascii_uppercase


def load_arc():
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    rows, skipped = [], 0
    for ex in ds:
        labels, texts = ex["choices"]["label"], ex["choices"]["text"]
        # Some ARC questions label choices 1-4 instead of A-D; map by position.
        if ex["answerKey"] not in labels:
            skipped += 1
            continue
        rows.append({
            "id": ex["id"],
            "question": ex["question"],
            "choices": texts,
            "answer": LETTERS[labels.index(ex["answerKey"])],
        })
    print(f"ARC-Challenge: {len(rows)} usable questions ({skipped} skipped)")
    return rows


def load_mmlu():
    ds = load_dataset("cais/mmlu", "all", split="test")
    rows = [{
        "id": f"mmlu-{i}",
        "subject": ex["subject"],
        "question": ex["question"],
        "choices": ex["choices"],
        "answer": LETTERS[ex["answer"]],
    } for i, ex in enumerate(ds)]
    print(f"MMLU: {len(rows)} usable questions")
    return rows


def sample_and_write(rows, n, seed, path):
    sample = random.Random(seed).sample(rows, min(n, len(rows)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in sample:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    letters = [r["answer"] for r in sample]
    dist = {l: letters.count(l) for l in sorted(set(letters))}
    print(f"  wrote {len(sample)} questions to {path}  (answer letters: {dist})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()

    sample_and_write(load_arc(), args.n, args.seed, args.out / "arc_challenge" / f"test_{args.n}.jsonl")
    sample_and_write(load_mmlu(), args.n, args.seed, args.out / "mmlu" / f"test_{args.n}.jsonl")


if __name__ == "__main__":
    main()
