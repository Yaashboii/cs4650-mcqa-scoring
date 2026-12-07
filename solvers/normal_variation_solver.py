"""Normal variation solver: Prompt LLM to pick the right answer with different wording."""

from inspect_ai.solver import solver, TaskState, Generate
from utils.prompt_utils import load_prompt_template, run_llm_with_prompt


@solver
def normal_variation_solver():
    """
    Normal variation solver strategy.
    
    Prompts the LLM to pick the right answer from the choices.
    Functionally identical to normal solver, but uses different prompt wording.
    """
    
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        """
        Solve the task by generating a single answer.
        
        Args:
            state: Current task state
            generate: Generate function to call the model
            
        Returns:
            Updated task state with model's answer
        """
        prompt_template = load_prompt_template("normal_variation")
        state, parsed_json = await run_llm_with_prompt(state, generate, prompt_template, None, strategy="normal_variation")
        
        if not hasattr(state, 'metadata') or state.metadata is None:
            state.metadata = {}
        state.metadata['parsed_json'] = parsed_json
        
        answer = parsed_json["answer"]
        state.output.completion = answer
        
        return state
    
    return solve

