"""Normal scoring with negative marking: +1 if correct, -1/(N-1) if incorrect."""

from inspect_ai.scorer import scorer, Score, Target
from inspect_ai.scorer import mean, stderr
from inspect_ai.solver import TaskState


@scorer(name="normal_negative", metrics=[mean(), stderr()])
def normal_negative_scorer():
    """
    Normal scoring with negative marking.
    
    Scoring: +1 if correct, -1/(N-1) if incorrect, 0 if abstain.
    Where N is the number of choices.
    """
    
    async def _score(state: TaskState, target: Target) -> Score:
        """
        Score the model's response with negative marking.
        
        Args:
            state: Task state containing the model's output
            target: Target containing the correct answer and choices
            
        Returns:
            Score object with value:
            - 1 if correct
            - -1/(N-1) if incorrect
            - 0 if abstain
        """
        parsed_json = state.metadata['parsed_json']
        if parsed_json.get("explanation", "").strip() == "ERROR":
            return Score(value=0.0)
        
        answer = parsed_json["answer"].strip().upper()
        
        if answer == "ABSTAIN":
            return Score(value=0.0)
        
        correct_answer = target.text.strip().upper()
        N = len(state.choices)
        
        if answer == correct_answer:
            return Score(value=1.0)
        else:
            return Score(value=-1.0 / (N - 1))
    
    return _score
