"""Enums for scoring strategies."""

from enum import Enum
from typing import List


class ScoringStrategy(Enum):
    """Enumeration of available scoring strategies."""
    
    NORMAL = "normal"
    NORMAL_VARIATION = "normal_variation"
    NORMAL_NEGATIVE = "normal_negative"
    ELIMINATION = "elimination"
    ELIMINATION_NEGATIVE = "elimination_negative"
    CONFIDENCE = "confidence"
    PERSONAL_POINT = "personal_point"
    ANSWER_UNTIL_CORRECT = "answer_until_correct"
    SELF_REFINE = "self_refine"
    
    @classmethod
    def validate_strategies_list(cls, strategies: List[str]) -> None:
        """Validate that all strategies in the list are valid enum values.
        
        Args:
            strategies: List of strategy names to validate
            
        Raises:
            ValueError: If any strategy is invalid
        """
        valid_values = {strategy.value for strategy in cls}
        invalid = set(strategies) - valid_values
        if invalid:
            raise ValueError(f"Invalid scoring strategies: {invalid}. Valid strategies are: {valid_values}")

