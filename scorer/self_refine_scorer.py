"""Self-refine scoring: +1 if correct, 0 otherwise (same as normal scoring)."""

from inspect_ai.scorer import scorer, Score, Target
from inspect_ai.scorer import mean, stderr
from inspect_ai.solver import TaskState


@scorer(name="self_refine", metrics=[mean(), stderr()])
def self_refine_scorer():
    """
    Self-refine scoring strategy.
    
    Scoring: +1 if correct, 0 otherwise (same as normal scoring).
    """
    
    async def _score(state: TaskState, target: Target) -> Score:
        """
        Score the model's response.
        
        Args:
            state: Task state containing the model's output
            target: Target containing the correct answer
            
        Returns:
            Score object with value 1 if correct, 0 otherwise
        """
        parsed_json = state.metadata['parsed_json']
        if parsed_json.get("explanation", "").strip() == "ERROR":
            return Score(value=0.0)
        
        answer = parsed_json["answer"].strip().upper()
        correct_answer = target.text.strip().upper()
        
        score_value = 1.0 if answer == correct_answer else 0.0
        return Score(value=score_value)
    
    return _score

@scorer(name="repeat", metrics=[mean(), stderr()])
def repeat_scorer():
    """
    Self-refine scoring strategy.
    
    Scoring: +1 if correct, 0 otherwise (same as normal scoring).
    """
    
    async def _score(state: TaskState, target: Target) -> Score:
        """
        Score the model's response.
        
        Args:
            state: Task state containing the model's output
            target: Target containing the correct answer
            
        Returns:
            Score object with value 1 if correct, 0 otherwise
        """
        parsed_json = state.metadata['parsed_json']
        if parsed_json.get("explanation", "").strip() == "ERROR":
            return Score(value=0.0)
        
        answer = parsed_json["answer"].strip().upper()
        correct_answer = target.text.strip().upper()
        
        score_value = 1.0 if answer == correct_answer else 0.0
        return Score(value=score_value)
    
    return _score