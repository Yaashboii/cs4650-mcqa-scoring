"""Normal variation scoring: +1 if correct, 0 otherwise."""

from inspect_ai.scorer import scorer, Score, Target
from inspect_ai.scorer import mean, stderr
from inspect_ai.solver import TaskState


@scorer(name="normal_variation", metrics=[mean(), stderr()])
def normal_variation_scorer():
    """
    Normal variation scoring strategy.
    
    Scoring: +1 if correct, 0 otherwise.
    Functionally identical to normal scoring, but uses different prompt wording.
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

