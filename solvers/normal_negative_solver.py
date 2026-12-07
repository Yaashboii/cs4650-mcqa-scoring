"""Normal solver with negative marking: Prompt LLM to pick right answer or abstain."""

from inspect_ai.solver import solver, TaskState, Generate
from utils.prompt_utils import load_prompt_template, run_llm_with_prompt


@solver
def normal_negative_solver():
    """
    Normal solver with negative marking strategy.
    
    Prompts the LLM to pick the right answer or abstain from answering.
    """
    
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        """
        Solve the task by generating an answer or abstention.
        
        Args:
            state: Current task state
            generate: Generate function to call the model
            
        Returns:
            Updated task state with model's answer or abstention
        """
        prompt_template = load_prompt_template("normal_negative")
        state, parsed_json = await run_llm_with_prompt(state, generate, prompt_template, None, strategy="normal_negative")
        
        if not hasattr(state, 'metadata') or state.metadata is None:
            state.metadata = {}
        state.metadata['parsed_json'] = parsed_json
        
        answer = parsed_json["answer"]
        state.output.completion = answer
        
        return state
    
    return solve
