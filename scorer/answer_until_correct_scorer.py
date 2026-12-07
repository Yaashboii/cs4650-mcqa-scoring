"""Answer until correct: Score based on number of attempts before getting correct answer."""

from inspect_ai.scorer import scorer, Score, Target
from inspect_ai.scorer import mean, stderr
from inspect_ai.solver import TaskState


@scorer(name="answer_until_correct", metrics=[mean(), stderr()])
def answer_until_correct_scorer():
    """
    Answer until correct scoring strategy.
    
    Scoring: (num_remaining - 1) / (N - 1) when correct
    where num_remaining = N - attempts, and N is total number of choices.
    """
    
    async def _score(state: TaskState, target: Target) -> Score:
        """
        Score based on number of attempts made.
        
        Args:
            state: Task state containing metadata about number of attempts
            target: Target containing all choices
            
        Returns:
            Score object with value = (num_remaining - 1) / (N - 1)
            where num_remaining = N - attempts
        """
        parsed_json = state.metadata.get('parsed_json')
        if parsed_json and parsed_json.get("explanation", "").strip() == "ERROR":
            return Score(value=0.0)
        
        attempts = state.metadata['attempts']
        N = len(state.choices)
        num_remaining = N - attempts + 1
        score_value = (num_remaining - 1) / (N - 1)
        
        return Score(
            value=score_value,
            metadata={'attempts': attempts, 'num_remaining': num_remaining}
        )
    
    return _score
