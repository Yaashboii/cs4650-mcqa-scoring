"""Checkpoint utilities for saving and loading evaluation results."""

import json
from pathlib import Path
from typing import Optional, Any


def extract_dataset_name(dataset_path: str) -> str:
    """Extract dataset name from dataset path.
    
    Args:
        dataset_path: Path to the dataset file
        
    Returns:
        Dataset name extracted from the path
    """
    path = Path(dataset_path)
    # If path is like "local_datasets/DATASET_NAME/train.jsonl", extract DATASET_NAME
    parts = path.parts
    if len(parts) >= 2 and parts[-2] != path.name:
        # Parent directory name is likely the dataset name
        return parts[-2]
    # Otherwise, use the filename without extension
    return path.stem


def sanitize_model_name(model: str) -> str:
    """Sanitize model name for file paths.
    
    Args:
        model: Model name (may contain slashes)
        
    Returns:
        Sanitized model name with slashes replaced by underscores
    """
    return model.replace("/", "_")


class CheckpointManager:
    """Manages checkpoint saving and loading for evaluation results.

    Checkpoints are saved with the structure:
    {base_dir}/{run_name}/{dataset_name}/{model_sanitized}/{strategy}.json

    CS 4650 change: the paper pickled the whole EvalLog here (about 400 MB per
    1,000-question run once log-probs are on), duplicating the .eval file in
    logs/. Nothing read it back; only its existence was checked, to skip
    finished runs. The checkpoint is now a small JSON marker pointing to the log.
    """
    
    def __init__(self, base_dir: str = "results"):
        """Initialize checkpoint manager.
        
        Args:
            base_dir: Base directory for storing checkpoints (default: "results")
        """
        self.base_dir = Path(base_dir)
    
    def get_checkpoint_path(
        self,
        run_name: str,
        dataset_path: str,
        model: str,
        strategy: str,
    ) -> Path:
        """Get the checkpoint file path for given parameters.
        
        Args:
            run_name: Run name identifier
            dataset_path: Path to the dataset file
            model: Model name
            strategy: Strategy name
            
        Returns:
            Path to the checkpoint file
        """
        dataset_name = extract_dataset_name(dataset_path)
        model_sanitized = sanitize_model_name(model)
        checkpoint_dir = self.base_dir / run_name / dataset_name / model_sanitized
        return checkpoint_dir / f"{strategy}.json"
    
    def exists(
        self,
        run_name: str,
        dataset_path: str,
        model: str,
        strategy: str,
    ) -> bool:
        """Check if checkpoint exists.
        
        Args:
            run_name: Run name identifier
            dataset_path: Path to the dataset file
            model: Model name
            strategy: Strategy name
            
        Returns:
            True if checkpoint exists, False otherwise
        """
        checkpoint_path = self.get_checkpoint_path(run_name, dataset_path, model, strategy)
        return checkpoint_path.exists()
    
    def save(
        self,
        data: Any,
        run_name: str,
        dataset_path: str,
        model: str,
        strategy: str,
    ) -> Path:
        """Save checkpoint: a small JSON marker for a finished run.

        Args:
            data: eval_logs returned by inspect_ai.eval (only a summary is kept)
            run_name: Run name identifier
            dataset_path: Path to the dataset file
            model: Model name
            strategy: Strategy name

        Returns:
            Path to the saved checkpoint file
        """
        checkpoint_path = self.get_checkpoint_path(run_name, dataset_path, model, strategy)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        log = data[0]
        results = log.results
        marker = {
            "status": log.status,
            "log": log.location,  # the full .eval log (samples, log-probs, ...)
            "run_name": run_name,
            "dataset": dataset_path,
            "model": model,
            "strategy": strategy,
            "total_samples": results.total_samples if results else None,
            "completed_samples": results.completed_samples if results else None,
            "errored_samples": sum(1 for s in (log.samples or []) if s.error),
            "metrics": {
                score.name: {name: metric.value for name, metric in score.metrics.items()}
                for score in (results.scores if results else [])
            },
            "started_at": log.stats.started_at,
            "completed_at": log.stats.completed_at,
        }
        with open(checkpoint_path, "w", encoding="utf-8") as f:
            json.dump(marker, f, indent=2)

        return checkpoint_path
    
    def load(
        self,
        run_name: str,
        dataset_path: str,
        model: str,
        strategy: str,
    ) -> Any:
        """Load checkpoint.
        
        Args:
            run_name: Run name identifier
            dataset_path: Path to the dataset file
            model: Model name
            strategy: Strategy name
            
        Returns:
            The marker dict (use its "log" path with inspect_ai.log.read_eval_log
            for the full results)

        Raises:
            FileNotFoundError: If checkpoint does not exist
        """
        checkpoint_path = self.get_checkpoint_path(run_name, dataset_path, model, strategy)

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        with open(checkpoint_path, encoding="utf-8") as f:
            return json.load(f)

