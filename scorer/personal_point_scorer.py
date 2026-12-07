"""Personal point allocation: Score using Brier scoring based on probability distribution over choices."""

from inspect_ai.scorer import scorer, Score, Target
from inspect_ai.scorer import mean, stderr
from inspect_ai.solver import TaskState


@scorer(name="personal_point", metrics=[mean(), stderr()])
def personal_point_scorer():
    """
    Personal point allocation scoring strategy.
    
    Scoring: Returns Brier score based on probability distribution over all choices.
    Brier score = sum over all choices of (predicted_probability - actual_outcome)^2
    Since Brier is a loss function (lower is better), we transform it to (2 - Brier_score) / 2
    so that higher scores are better, with normalized bounds [0, 1] where 1 is perfect and 0 is worst.
    
    The model provides confidence scores (probabilities) over all choices.
    """
    
    async def _score(state: TaskState, target: Target) -> Score:
        """
        Score based on Brier score of probability distribution.
        
        Args:
            state: Task state containing the model's output (confidence scores for each choice)
            target: Target containing the correct answer
            
        Returns:
            Score object with value equal to (2 - Brier_score) / 2 where Brier_score is
            the Brier score of the probability distribution. Normalized bounds are [0, 1] where
            1 is perfect prediction and 0 is worst case.
        """
        parsed_json = state.metadata['parsed_json']
        if parsed_json.get("explanation", "").strip() == "ERROR":
            return Score(value=0.0)
        
        allocations = parsed_json["allocations"]
        correct_answer = target.text.strip().upper()
        
        # Calculate Brier score: sum over all choices of (predicted_prob - actual_outcome)^2
        # For correct answer: (weight - 1)^2
        # For incorrect answers: weight^2
        brier_score = 0.0
        for choice, weight in allocations.items():
            if choice == correct_answer:
                brier_score += (weight - 1.0) ** 2
            else:
                brier_score += weight ** 2
        
        # Transform so higher is better: (2 - Brier_score) / 2
        # Normalized bounds: [0, 1] where 1 is perfect (Brier=0) and 0 is worst (Brier=2)
        score_value = (2.0 - brier_score) / 2.0
        
        return Score(value=score_value)
    
    return _score
