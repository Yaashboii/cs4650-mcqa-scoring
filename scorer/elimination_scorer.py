"""Elimination testing: +1 for each incorrect option eliminated, 0 if correct answer eliminated."""

from inspect_ai.scorer import scorer, Score, Target
from inspect_ai.scorer import mean, stderr
from inspect_ai.solver import TaskState


@scorer(name="elimination", metrics=[mean(), stderr()])
def elimination_scorer():
    """
    Elimination testing scoring strategy.
    
    Scoring: (number of incorrect options eliminated) / (number of distractors).
    If the correct answer is eliminated, score is 0.
    Normalized by number of distractors (num_choices - 1) so MCQs with more choices don't have an advantage.
    """
    
    async def _score(state: TaskState, target: Target) -> Score:
        """
        Score based on eliminated options.
        
        Args:
            state: Task state containing the model's output (eliminated options)
            target: Target containing the correct answer and all choices
            
        Returns:
            Score object with value:
            - (Number of incorrect options eliminated) / (Number of distractors)
            - 0 if correct answer is among eliminated options
        """
        parsed_json = state.metadata['parsed_json']
        if parsed_json.get("explanation", "").strip() == "ERROR":
            return Score(value=0.0)
        
        eliminated = parsed_json["eliminated"]
        eliminated = [item.strip().upper() for item in eliminated]
        
        correct_answer = target.text.strip().upper()
        
        if correct_answer in eliminated:
            return Score(value=0.0)
        
        num_choices = len(state.choices)
        num_distractors = num_choices - 1
        
        choice_letters = [chr(65 + i) for i in range(num_choices)]
        
        eliminated_incorrect = [opt for opt in eliminated if opt in choice_letters and opt != correct_answer]
        score_value = float(len(eliminated_incorrect)) / num_distractors
        
        return Score(value=score_value)
    
    return _score
