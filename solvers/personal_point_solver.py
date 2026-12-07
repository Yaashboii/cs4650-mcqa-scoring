"""Personal point allocation solver: Prompt LLM to give confidence scores over all choices."""

from inspect_ai.solver import solver, TaskState, Generate
from utils.prompt_utils import load_prompt_template, run_llm_with_prompt


@solver
def personal_point_solver():
    """
    Personal point allocation solver strategy.
    
    Prompts the LLM to provide confidence scores over all choices.
    """
    
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        """
        Solve the task by generating confidence scores for all choices.
        
        Args:
            state: Current task state
            generate: Generate function to call the model
            
        Returns:
            Updated task state with model's confidence scores for each choice
        """
        prompt_template = load_prompt_template("personal_point")
        state, parsed_json = await run_llm_with_prompt(state, generate, prompt_template, None, strategy="personal_point")
        
        allocations = parsed_json["allocations"]
        total = sum(allocations.values())
        
        if total > 0:
            normalized_allocations = {k: v / total for k, v in allocations.items()}
        else:
            num_choices = len(allocations)
            normalized_allocations = {k: 1.0 / num_choices if num_choices > 0 else 0.0 for k in allocations.keys()}
        
        parsed_json["allocations"] = normalized_allocations
        
        if not hasattr(state, 'metadata') or state.metadata is None:
            state.metadata = {}
        state.metadata['parsed_json'] = parsed_json
        
        allocation_str = ", ".join([f"{k}:{v}" for k, v in normalized_allocations.items()])
        
        state.output.completion = allocation_str
        
        return state
    
    return solve
