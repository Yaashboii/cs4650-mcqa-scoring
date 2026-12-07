"""Confidence solver: Prompt LLM to give answer with confidence score."""

from inspect_ai.solver import solver, TaskState, Generate
from utils.prompt_utils import load_prompt_template, run_llm_with_prompt


@solver
def confidence_solver():
    """
    Confidence-based marking solver strategy.
    
    Prompts the LLM to provide an answer along with a confidence score.
    """
    
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        """
        Solve the task by generating an answer with confidence.
        
        Args:
            state: Current task state
            generate: Generate function to call the model
            
        Returns:
            Updated task state with model's answer and confidence score
        """
        prompt_template = load_prompt_template("confidence")
        state, parsed_json = await run_llm_with_prompt(state, generate, prompt_template, None, strategy="confidence")
        
        if not hasattr(state, 'metadata') or state.metadata is None:
            state.metadata = {}
        state.metadata['parsed_json'] = parsed_json
        
        answer = parsed_json["answer"]
        confidence = int(parsed_json["confidence"])
        output_str = f"{answer}, {confidence}"
        
        state.output.completion = output_str
        
        return state
    
    return solve
