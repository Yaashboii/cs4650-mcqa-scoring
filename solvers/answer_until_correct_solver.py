"""Answer until correct solver: Prompt LLM to answer, retry if wrong."""

from inspect_ai.solver import solver, TaskState, Generate
from utils.prompt_utils import load_prompt_template, run_llm_with_prompt


@solver
def answer_until_correct_solver():
    """
    Answer until correct solver strategy.
    
    Prompts the LLM to get an answer. If correct, done. If wrong, tries again.
    """
    
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        """
        Solve the task by generating answers until correct.
        
        Args:
            state: Current task state
            generate: Generate function to call the model
            
        Returns:
            Updated task state with final correct answer and attempt count in metadata
        """
        prompt_template = load_prompt_template("answer_until_correct")
        
        attempts = 0
        max_attempts = len(state.choices)
        attempted_answers = set()
        all_parsed_json = []
        
        original_state = state
        original_question = state.user_prompt.text  # Preserve original question text
        
        while attempts < max_attempts:
            original_state.user_prompt.text = original_question
            
            current_prompt_template = prompt_template
            if attempts > 0:
                feedback = f"\n\n<feedback>\nYou have already tried answering with the following choices, which were incorrect: {list(attempted_answers)}. Do not select any of these choices as the correct answer.\n</feedback>\n"
                current_prompt_template = prompt_template.replace('</task>\n', '</task>\n' + feedback)
            
            current_state, parsed_json = await run_llm_with_prompt(
                original_state, 
                generate, 
                current_prompt_template, 
                None,
                strategy="answer_until_correct"
            )
            
            all_parsed_json.append(parsed_json)
            
            answer = parsed_json["answer"].strip().upper()
            attempts += 1
            attempted_answers.add(answer)
            
            target = state.target.text.strip().upper()
            if answer == target:
                current_state.output.completion = answer
                state = current_state
                break
            else:
                current_state.output.completion = answer
                state = current_state
        
        if not hasattr(state, 'metadata') or state.metadata is None:
            state.metadata = {}
        state.metadata['parsed_json'] = all_parsed_json[-1]
        state.metadata['all_parsed_json'] = all_parsed_json
        state.metadata['attempts'] = attempts
        state.metadata['attempted_answers'] = list(attempted_answers)
        
        return state
    
    return solve
