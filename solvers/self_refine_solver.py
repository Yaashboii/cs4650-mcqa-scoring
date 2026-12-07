"""Self-refine solver: Run normal.txt first, then run self_refine.txt on top of it."""

from inspect_ai.solver import solver, TaskState, Generate
from utils.prompt_utils import load_prompt_template, run_llm_with_prompt


@solver
def self_refine_solver():
    """
    Self-refine solver strategy.
    
    First runs normal.txt to get an initial answer, then runs self_refine.txt
    with the original answer to allow the model to refine its response.
    """
    
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        """
        Solve the task by first getting an initial answer, then refining it.
        
        Args:
            state: Current task state
            generate: Generate function to call the model
            
        Returns:
            Updated task state with model's refined answer
        """
        # Save the original question
        original_question = state.user_prompt.text
        
        # Step 1: Run normal.txt to get the original answer
        normal_prompt_template = load_prompt_template("normal")
        state, original_parsed_json = await run_llm_with_prompt(
            state, generate, normal_prompt_template, None, strategy="normal"
        )
        original_answer = original_parsed_json.get("answer", "")
        
        # Step 2: Restore the original question and run self_refine.txt
        state.user_prompt.text = original_question
        self_refine_prompt_template = load_prompt_template("self_refine")
        state, parsed_json = await run_llm_with_prompt(
            state, generate, self_refine_prompt_template, None, strategy="self_refine", original_answer=original_answer
        )
        
        if not hasattr(state, 'metadata') or state.metadata is None:
            state.metadata = {}
        state.metadata['parsed_json'] = parsed_json
        
        answer = parsed_json["answer"]
        state.output.completion = answer
        
        return state
    
    return solve

@solver
def repeat_solver():
    """
    Repeat solver strategy (ablation).
    
    Runs normal.txt twice as an ablation
    """
    
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        """
        Solve the task by first getting an initial answer, then refining it.
        
        Args:
            state: Current task state
            generate: Generate function to call the model
            
        Returns:
            Updated task state with model's refined answer
        """
        # Save the original question
        original_question = state.user_prompt.text
        
        # Step 1: Run normal.txt to get the original answer
        normal_prompt_template = load_prompt_template("normal")
        state, original_parsed_json = await run_llm_with_prompt(
            state, generate, normal_prompt_template, None, strategy="normal"
        )
        
        # Step 2: Restore the original question and run self_refine.txt
        state.user_prompt.text = original_question
        self_refine_prompt_template = load_prompt_template("normal")
        state, parsed_json = await run_llm_with_prompt(
            state, generate, self_refine_prompt_template, None, strategy="repeat"
        )
        
        if not hasattr(state, 'metadata') or state.metadata is None:
            state.metadata = {}
        state.metadata['parsed_json'] = parsed_json
        
        answer = parsed_json["answer"]
        state.output.completion = answer
        
        return state
    
    return solve