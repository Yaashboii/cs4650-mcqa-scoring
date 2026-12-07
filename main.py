"""Main endpoint for MCQA scoring evaluation."""

from inspect_ai import task, Task, eval
from typing import Optional
import os
from pathlib import Path

from utils.load_mcqa_task import load_mcqa_dataset
from utils.enums import ScoringStrategy
from utils.factory import get_scorer_and_solver, parse_strategy
from utils.checkpoint import CheckpointManager, sanitize_model_name, extract_dataset_name


@task
def mcqa_scoring(
    strategy: str,
    dataset_path: str,
    limit: Optional[int] = None,
):
    """Task that loads a dataset and runs evaluation with specified scoring strategy.
    
    Args:
        strategy: Scoring strategy name (must match ScoringStrategy enum value)
        dataset_path: Path to the dataset file
        limit: Optional limit on number of samples to evaluate
    """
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
):
    """Run evaluation using eval() function.
    
    Args:
        strategy: Scoring strategy name (must match ScoringStrategy enum value)
        dataset_path: Path to the dataset file
        model: Model name to use for evaluation
        limit: Optional limit on number of samples to evaluate
        run_name: Run name for log file pattern. Defaults to "default".
                  Constructs pattern as {run_name}_{dataset_name}_{model}_{strategy}
        
    Returns:
        Evaluation logs from inspect_ai
    """
    dataset_name = extract_dataset_name(dataset_path)
    model_sanitized = sanitize_model_name(model)
    log_file_pattern = f"{run_name}_{dataset_name}_{model_sanitized}_{strategy}"
    os.environ["INSPECT_EVAL_LOG_FILE_PATTERN"] = log_file_pattern
    
    eval_logs = eval(
        "main.py@mcqa_scoring",
        model=model,
        limit=limit,
        retry_on_error=5,
        no_fail_on_error=True,
        task_args={
            "strategy": strategy,
            "dataset_path": dataset_path,
        },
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
    
    args = parser.parse_args()
    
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
    )
    
    # Save results
    checkpoint_path = checkpoint_manager.save(
        eval_logs, args.run_name, args.dataset, args.model, args.strategy
    )
    print(f"Results saved to {checkpoint_path}")

