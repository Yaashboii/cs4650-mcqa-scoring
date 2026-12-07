"""Factory functions for creating scorers and solvers."""

from utils.enums import ScoringStrategy
from scorer import (
    normal_scorer,
    normal_variation_scorer,
    normal_negative_scorer,
    elimination_scorer,
    elimination_negative_scorer,
    confidence_scorer,
    personal_point_scorer,
    answer_until_correct_scorer,
    self_refine_scorer,
)
from solvers import (
    normal_solver,
    normal_variation_solver,
    normal_negative_solver,
    elimination_solver,
    elimination_negative_solver,
    confidence_solver,
    personal_point_solver,
    answer_until_correct_solver,
    self_refine_solver,
)


def get_scorer_and_solver(strategy: ScoringStrategy):
    """Get the appropriate scorer and solver for a given strategy.
    
    Args:
        strategy: The scoring strategy enum value
        
    Returns:
        Tuple of (scorer, solver) instances
    """
    strategy_map = {
        ScoringStrategy.NORMAL: (normal_scorer(), normal_solver()),
        ScoringStrategy.NORMAL_VARIATION: (normal_variation_scorer(), normal_variation_solver()),
        ScoringStrategy.NORMAL_NEGATIVE: (normal_negative_scorer(), normal_negative_solver()),
        ScoringStrategy.ELIMINATION: (elimination_scorer(), elimination_solver()),
        ScoringStrategy.ELIMINATION_NEGATIVE: (elimination_negative_scorer(), elimination_negative_solver()),
        ScoringStrategy.CONFIDENCE: (confidence_scorer(), confidence_solver()),
        ScoringStrategy.PERSONAL_POINT: (personal_point_scorer(), personal_point_solver()),
        ScoringStrategy.ANSWER_UNTIL_CORRECT: (answer_until_correct_scorer(), answer_until_correct_solver()),
        ScoringStrategy.SELF_REFINE: (self_refine_scorer(), self_refine_solver()),
    }
    
    return strategy_map[strategy]


def parse_strategy(strategy: str) -> ScoringStrategy:
    """Parse and validate a strategy string.
    
    Args:
        strategy: Strategy name string
        
    Returns:
        ScoringStrategy enum value
        
    Raises:
        ValueError: If strategy is invalid
    """
    try:
        return ScoringStrategy(strategy)
    except ValueError:
        valid_strategies = [s.value for s in ScoringStrategy]
        raise ValueError(
            f"Invalid strategy '{strategy}'. Valid strategies are: {valid_strategies}"
        )
