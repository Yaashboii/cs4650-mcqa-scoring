"""Elimination testing with negative marking: +1 per incorrect eliminated, -N per correct eliminated."""

from inspect_ai.scorer import scorer, Score, Target
from inspect_ai.scorer import mean, stderr
from inspect_ai.solver import TaskState


@scorer(name="elimination_negative", metrics=[mean(), stderr()])
def elimination_negative_scorer():
    """
    Elimination testing with negative marking.
    
    Scoring: ((number of incorrect options eliminated) - N * (number of correct options eliminated)) / (number of distractors).
    Where N is total number of choices.
    Normalized by number of distractors (num_choices - 1) so MCQs with more choices don't have an advantage.
    """
    
    async def _score(state: TaskState, target: Target) -> Score:
        """
        Score based on eliminated options with negative marking.
        
        Args:
            state: Task state containing the model's output (eliminated options)
            target: Target containing the correct answer and all choices
            
        Returns:
            Score object with value:
            - ((Number of incorrect options eliminated) - N * (Number of correct options eliminated)) / (Number of distractors)
        """
        parsed_json = state.metadata['parsed_json']
        if parsed_json.get("explanation", "").strip() == "ERROR":
            return Score(value=0.0)
        
        eliminated = parsed_json["eliminated"]
        eliminated = [item.strip().upper() for item in eliminated]
        
        correct_answer = target.text.strip().upper()
        N = len(state.choices)
        num_distractors = N - 1
        
        choice_letters = [chr(65 + i) for i in range(N)]
        
        score_value = 0.0
        for opt in eliminated:
            if opt == correct_answer:
                score_value -= N
            elif opt in choice_letters and opt != correct_answer:
                score_value += 1.0
        
        # Normalize by number of distractors
        score_value = score_value / num_distractors
        
        return Score(value=score_value)
    
    return _score
