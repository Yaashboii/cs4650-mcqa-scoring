"""Elimination solver with negative marking: Prompt LLM to eliminate incorrect answers."""

from inspect_ai.solver import solver, TaskState, Generate
from utils.prompt_utils import load_prompt_template, run_llm_with_prompt


@solver
def elimination_negative_solver():
    """
    Elimination testing with negative marking solver strategy.
    
    Prompts the LLM to eliminate as many answers that it thinks are incorrect.
    Same as EliminationSolver but with different scoring.
    """
    
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        """
        Solve the task by generating a list of eliminated options.
        
        Args:
            state: Current task state
            generate: Generate function to call the model
            
        Returns:
            Updated task state with model's list of eliminated options
        """
        prompt_template = load_prompt_template("elimination_negative")
        state, parsed_json = await run_llm_with_prompt(state, generate, prompt_template, None, strategy="elimination_negative")
        
        if not hasattr(state, 'metadata') or state.metadata is None:
            state.metadata = {}
        state.metadata['parsed_json'] = parsed_json
        
        eliminated = parsed_json["eliminated"]
        eliminated_str = ", ".join(eliminated)
        
        state.output.completion = eliminated_str
        
        return state
    
    return solve
