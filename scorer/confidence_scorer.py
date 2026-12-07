"""Confidence-based marking: Score using Confidence-Based Marking (CBM) scheme."""

from inspect_ai.scorer import scorer, Score, Target
from inspect_ai.scorer import mean, stderr
from inspect_ai.solver import TaskState


@scorer(name="confidence_based_marking", metrics=[mean(), stderr()])
def confidence_scorer():
    """
    Confidence-based marking scoring strategy.
    
    Scoring: Uses Confidence-Based Marking (CBM) with discrete confidence levels:
    - C=1 (low): +1 if correct, 0 if wrong
    - C=2 (mid): +2 if correct, -2 if wrong
    - C=3 (high): +3 if correct, -6 if wrong
    
    Raw scores are normalized to [0, 1] using (score + 6) / 9, where 1 is best and 0 is worst.
    """
    
    async def _score(state: TaskState, target: Target) -> Score:
        """
        Score using Confidence-Based Marking scheme.
        
        Args:
            state: Task state containing the model's output (answer + confidence)
            target: Target containing the correct answer
            
        Returns:
            Score object with normalized CBM score value in [0, 1] range.
        """
        parsed_json = state.metadata['parsed_json']
        if parsed_json.get("explanation", "").strip() == "ERROR":
            return Score(value=0.0)
        
        answer = parsed_json["answer"].strip().upper()
        
        try:
            confidence = int(parsed_json["confidence"])
            if confidence not in [1, 2, 3]:
                confidence = 1
        except (ValueError, TypeError, KeyError):
            confidence = 1
        
        correct_answer = target.text.strip().upper()
        is_correct = (answer == correct_answer)
        
        # Calculate raw CBM score
        if confidence == 1:
            raw_score = 1.0 if is_correct else 0.0
        elif confidence == 2:
            raw_score = 2.0 if is_correct else -2.0
        else:
            raw_score = 3.0 if is_correct else -6.0
        
        # Normalize from [-6, 3] to [0, 1]
        # Formula: (score - min) / (max - min) = (score - (-6)) / (3 - (-6)) = (score + 6) / 9
        score_value = (raw_score + 6.0) / 9.0
        
        return Score(value=score_value)
    
    return _score
