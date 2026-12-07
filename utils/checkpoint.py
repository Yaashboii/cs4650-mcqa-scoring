"""Checkpoint utilities for saving and loading evaluation results."""

import pickle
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
    {base_dir}/{run_name}/{dataset_name}/{model_sanitized}/{strategy}.pkl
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
        return checkpoint_dir / f"{strategy}.pkl"
    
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
        """Save checkpoint.
        
        Args:
            data: Data to save (typically eval_logs)
            run_name: Run name identifier
            dataset_path: Path to the dataset file
            model: Model name
            strategy: Strategy name
            
        Returns:
            Path to the saved checkpoint file
        """
        checkpoint_path = self.get_checkpoint_path(run_name, dataset_path, model, strategy)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(checkpoint_path, "wb") as f:
            pickle.dump(data, f)
        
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
            Loaded data from checkpoint
            
        Raises:
            FileNotFoundError: If checkpoint does not exist
        """
        checkpoint_path = self.get_checkpoint_path(run_name, dataset_path, model, strategy)
        
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        with open(checkpoint_path, "rb") as f:
            return pickle.load(f)

