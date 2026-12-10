"""Main endpoint for MCQA scoring evaluation."""

from inspect_ai import task, Task, eval
from typing import Optional
import os
from pathlib import Path

from utils.load_mcqa_task import load_mcqa_dataset
from utils.enums import ScoringStrategy
from utils.factory import get_scorer_and_solver, parse_strategy
from utils.checkpoint import CheckpointManager, sanitize_model_name, extract_dataset_name
from utils.answer_logprobs import LOGPROB_STRATEGIES, TOP_LOGPROBS
from utils.mlx_provider import mlx_provider  # noqa: F401
from utils import prefill as prefill_utils


@task
def mcqa_scoring(
    strategy: str,
    dataset_path: str,
    limit: Optional[int] = None,
    prefill: bool = False,
):
    """Task that loads a dataset and runs evaluation with specified scoring strategy.
    
    Args:
        strategy: Scoring strategy name (must match ScoringStrategy enum value)
        dataset_path: Path to the dataset file
        limit: Optional limit on number of samples to evaluate
        prefill: Start each reply with the scheme's JSON opening (CS 4650
            addition, utils/prefill.py). A task argument so the log records it.
    """
    prefill_utils.set_enabled(prefill)
    scoring_strategy = parse_strategy(strategy)
    dataset = load_mcqa_dataset(dataset_path)
    scorer, solver = get_scorer_and_solver(scoring_strategy)
    
    return Task(
        dataset=dataset,
        solver=solver,
        scorer=scorer,
    )


def run_eval(
    strategy: str,
    dataset_path: str,
    model: str,
    limit: Optional[int] = None,
    run_name: str = "default",
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    prefill: bool = True,
):
    """Run evaluation using eval() function.

    Args:
        strategy: Scoring strategy name (must match ScoringStrategy enum value)
        dataset_path: Path to the dataset file
        model: Model name to use for evaluation
        limit: Optional limit on number of samples to evaluate
        run_name: Run name for log file pattern. Defaults to "default".
                  Constructs pattern as {run_name}_{dataset_name}_{model}_{strategy}
        temperature: Sampling temperature passed to Inspect (CS 4650 addition).
        max_tokens: Max tokens per model reply passed to Inspect (CS 4650 addition).
        prefill: Response prefill and JSON stop sequences (CS 4650 addition).

    Returns:
        Evaluation logs from inspect_ai
    """
    dataset_name = extract_dataset_name(dataset_path)
    model_sanitized = sanitize_model_name(model)
    log_file_pattern = f"{run_name}_{dataset_name}_{model_sanitized}_{strategy}"
    os.environ["INSPECT_EVAL_LOG_FILE_PATTERN"] = log_file_pattern

    # CS 4650: Inspect's hf provider always generates with do_sample=True, and
    # transformers rejects temperature=0 when sampling. top_k=1 lets the sampler
    # pick only the most likely token, which is greedy decoding. vLLM and API
    # providers treat temperature=0 as greedy themselves.
    top_k = None
    if temperature == 0 and model.startswith("hf/"):
        temperature, top_k = None, 1

    # CS 4650: log-probs for the answer letter (see utils/answer_logprobs.py).
    logprob_args = {}
    if strategy in LOGPROB_STRATEGIES:
        logprob_args = {"logprobs": True, "top_logprobs": TOP_LOGPROBS}

    # CS 4650: response prefill and stop sequences (see utils/prefill.py).
    prefill_args = {}
    if prefill:
        prefill_args["stop_seqs"] = prefill_utils.STOP_SEQS
        if model.startswith("hf/"):
            prefill_utils.patch_hf_provider()
        elif model.startswith("vllm/"):
            prefill_args["extra_body"] = prefill_utils.vllm_extra_body(model.split("/", 1)[1])

    eval_logs = eval(
        "main.py@mcqa_scoring",
        model=model,
        limit=limit,
        retry_on_error=5,
        # CS 4650 fix: the original passed no_fail_on_error=True, which is the
        # CLI flag's name; eval() silently ignored it, so one question that kept
        # erroring failed the whole run. Errored questions are now recorded as
        # errors (excluded from Inspect's metrics; see extract_results.py).
        fail_on_error=False,
        task_args={
            "strategy": strategy,
            "dataset_path": dataset_path,
            "prefill": prefill,
        },
        temperature=temperature,
        top_k=top_k,
        max_tokens=max_tokens,
        **logprob_args,
        **prefill_args,
    )

    return eval_logs


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run MCQA scoring evaluation")
    parser.add_argument(
        "--strategy",
        type=str,
        required=True,
        choices=[s.value for s in ScoringStrategy],
        help="Scoring strategy to use",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Path to the dataset file",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model name to use for evaluation",
    )
    parser.add_argument(
        "--provider",
        choices=["hf", "vllm", "mlx", "mockllm"],
        help="Optional provider prefix; model strings may also include it directly",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of samples to evaluate",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default="default",
        help="Run name for log file pattern. Defaults to 'default'. Constructs pattern as {run_name}_{dataset_name}_{model}_{strategy}",
    )
    # CS 4650 additions: fixed generation settings so runs are reproducible and short.
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default 0: greedy decoding). Without it, Qwen samples at 0.7.",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=512,
        help="Max tokens per model reply (default 512; Inspect's hf default is 2048).",
    )
    parser.add_argument(
        "--prefill",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Start each reply with the scheme's JSON opening, e.g. {\"answer\": \", and stop "
             "at the end of the JSON (default on; --no-prefill for the paper's behaviour). "
             "See utils/prefill.py.",
    )

    args = parser.parse_args()

    if args.provider:
        providers = ("hf", "vllm", "mlx", "mockllm")
        model_provider = args.model.partition("/")[0]
        if model_provider in providers:
            if model_provider != args.provider:
                parser.error(f"--model uses {model_provider!r}, but --provider is {args.provider!r}")
        else:
            args.model = f"{args.provider}/{args.model}"
    
    # Initialize checkpoint manager
    checkpoint_manager = CheckpointManager(base_dir="results")
    
    # Check if results already exist
    if checkpoint_manager.exists(args.run_name, args.dataset, args.model, args.strategy):
        checkpoint_path = checkpoint_manager.get_checkpoint_path(
            args.run_name, args.dataset, args.model, args.strategy
        )
        print(f"Results already exist at {checkpoint_path}. Skipping evaluation.")
        exit(0)
    
    # Run evaluation
    eval_logs = run_eval(
        strategy=args.strategy,
        dataset_path=args.dataset,
        model=args.model,
        limit=args.limit,
        run_name=args.run_name,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        prefill=args.prefill,
    )

    # CS 4650 fix: eval() reports failures (e.g. a model that won't load) as a
    # log with status "error" instead of raising. The original saved that log
    # anyway, and the skip check above then treated the failed run as finished.
    status = eval_logs[0].status if eval_logs else "no log"
    if status != "success":
        error = eval_logs[0].error.message if eval_logs and eval_logs[0].error else ""
        print(f"Evaluation did not succeed (status: {status}). Not saving results. {error}")
        exit(1)

    errored = sum(1 for s in (eval_logs[0].samples or []) if s.error)
    if errored:
        print(f"WARNING: {errored} question(s) errored and are not in the score; "
              "see the 'errored' column from scripts/extract_results.py.")

    # Save results
    checkpoint_path = checkpoint_manager.save(
        eval_logs, args.run_name, args.dataset, args.model, args.strategy
    )
    print(f"Results saved to {checkpoint_path}")

