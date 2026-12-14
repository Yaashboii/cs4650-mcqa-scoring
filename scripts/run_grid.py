"""Run the full experiment grid: 8 models x 2 datasets x 5 scoring schemes.

Each combination is one `python main.py ...` run, so a crash in one run can't
take down the rest. Runs go smallest model first (all datasets and schemes for a
model before the next model). A run whose results/<run_name>/<dataset>/<model>/
<strategy>.json marker already exists is skipped, so after a crash or Ctrl-C just
run the same command again. main.py only writes the marker when the eval succeeded,
so failed runs are retried.

Examples:
    python scripts/run_grid.py --dry_run                        # list the 80 runs
    python scripts/run_grid.py --provider vllm                  # everything, on a GPU box
    python scripts/run_grid.py --models 0.5B-Instruct 1.5B-Instruct --datasets arc_challenge
    python scripts/run_grid.py --provider mockllm --datasets data/smoke/sample_5.jsonl --run_name gridtest

Models can be given short (0.5B, 0.5B-Instruct) or in full (Qwen/Qwen2.5-0.5B).
Datasets can be given by name (arc_challenge, mmlu) or as a path.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from utils.checkpoint import CheckpointManager  # noqa: E402

SIZES = ["0.5B", "1.5B", "3B", "7B"]
# Smallest first; base before instruct within a size.
MODELS = [f"Qwen/Qwen2.5-{size}{suffix}" for size in SIZES for suffix in ("", "-Instruct")]
DATASETS = {
    "arc_challenge": "data/arc_challenge/test_1000.jsonl",
    "mmlu": "data/mmlu/test_1000.jsonl",
}
STRATEGIES = ["normal", "normal_negative", "elimination", "confidence", "answer_until_correct"]
# mockllm is Inspect's fake model: it answers instantly, for testing this script.
PROVIDERS = ["hf", "vllm", "mlx", "mockllm"]


def resolve_models(names):
    if not names:
        return MODELS
    chosen = []
    for name in names:
        full = name if name.startswith("Qwen/") else f"Qwen/Qwen2.5-{name}"
        if full not in MODELS:
            sys.exit(f"Unknown model {name!r}. Choose from: "
                     + ", ".join(m.removeprefix("Qwen/Qwen2.5-") for m in MODELS))
        chosen.append(full)
    return [m for m in MODELS if m in chosen]  # keep smallest-first order


def resolve_datasets(names):
    if not names:
        return list(DATASETS.values())
    paths = []
    for name in names:
        path = DATASETS.get(name, name)
        if not (REPO / path).exists():
            sys.exit(f"Dataset {name!r} not found (looked for {REPO / path}). "
                     f"Names: {', '.join(DATASETS)}; or give a path. "
                     f"Run scripts/prepare_data.py if the data/ files are missing.")
        paths.append(path)
    return paths


def resolve_strategies(names):
    if not names:
        return STRATEGIES
    for name in names:
        if name not in STRATEGIES:
            sys.exit(f"Unknown strategy {name!r}. Choose from: {', '.join(STRATEGIES)}")
    return [s for s in STRATEGIES if s in names]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.split("\n")[2:]),
    )
    parser.add_argument("--provider", choices=PROVIDERS, default="hf",
                        help="model-string prefix: hf (transformers, works on CPU), "
                            "vllm (Linux + NVIDIA GPU), mlx (Apple Silicon), "
                            "mockllm (testing)")
    parser.add_argument("--models", nargs="+", help="subset of models (default: all 8)")
    parser.add_argument("--datasets", nargs="+", help="subset of datasets (default: both)")
    parser.add_argument("--strategies", nargs="+", help="subset of schemes (default: all 5)")
    parser.add_argument("--limit", type=int, help="only the first N questions of each dataset")
    parser.add_argument("--run_name", default="main")
    parser.add_argument("--dry_run", action="store_true", help="list the runs without running them")
    args = parser.parse_args()

    # results/ paths don't record --limit, so a limited run saved under "main"
    # would later be skipped as if the full run were done.
    if args.limit is not None and args.run_name == "main":
        sys.exit("--limit with run_name 'main' would save partial results where the full "
                 "runs go, and they'd be skipped later. Pass a different --run_name.")

    models = resolve_models(args.models)
    datasets = resolve_datasets(args.datasets)
    strategies = resolve_strategies(args.strategies)
    runs = [(m, d, s) for m in models for d in datasets for s in strategies]

    checkpoints = CheckpointManager(base_dir=str(REPO / "results"))
    done, failed, skipped = [], [], []
    print(f"{len(runs)} runs: {len(models)} models x {len(datasets)} datasets x "
          f"{len(strategies)} schemes, provider={args.provider}, run_name={args.run_name}"
          + (f", limit={args.limit}" if args.limit else ""))

    start = time.time()
    try:
        for i, (model, dataset, strategy) in enumerate(runs, start=1):
            model_str = f"{args.provider}/{model}"
            label = f"[{i}/{len(runs)}] {model_str} | {Path(dataset).parent.name} | {strategy}"

            if checkpoints.exists(args.run_name, dataset, model_str, strategy):
                print(f"{label}: skipped (results exist)")
                skipped.append(label)
                continue
            if args.dry_run:
                print(f"{label}: would run")
                continue

            print(f"\n{label}: running", flush=True)
            cmd = [sys.executable, "main.py", "--strategy", strategy, "--dataset", dataset,
                   "--model", model_str, "--run_name", args.run_name]
            if args.limit is not None:
                cmd += ["--limit", str(args.limit)]
            t0 = time.time()
            result = subprocess.run(cmd, cwd=REPO)
            minutes = (time.time() - t0) / 60
            # Trust the marker, not just the exit code: main.py writes it only on success.
            if result.returncode == 0 and checkpoints.exists(args.run_name, dataset, model_str, strategy):
                print(f"{label}: done in {minutes:.1f} min")
                done.append(f"{label} ({minutes:.1f} min)")
            else:
                print(f"{label}: FAILED (exit {result.returncode}) after {minutes:.1f} min; continuing")
                failed.append(f"{label} (exit {result.returncode})")
    except KeyboardInterrupt:
        print("\nInterrupted. Finished runs are saved; rerun the same command to continue.")

    if args.dry_run:
        print(f"\nDry run: {len(runs) - len(skipped)} to run, {len(skipped)} already done.")
        return

    print(f"\n=== Summary ({(time.time() - start) / 60:.1f} min) ===")
    for name, items in (("done", done), ("failed", failed), ("skipped", skipped)):
        print(f"{name}: {len(items)}")
        for item in items:
            print(f"    {item}")
    not_reached = len(runs) - len(done) - len(failed) - len(skipped)
    if not_reached:
        print(f"not reached: {not_reached}")
    if failed:
        print("Check logs/ (or `inspect view`) for the failed runs, then rerun this command.")
    sys.exit(1 if failed or not_reached else 0)


if __name__ == "__main__":
    main()
