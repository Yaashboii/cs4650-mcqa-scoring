"""Utility functions for loading prompts and running LLM inference with JSON parsing."""

import json
import re
import os
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from inspect_ai.solver import TaskState, Generate

from utils.answer_logprobs import LOGPROB_STRATEGIES, safe_answer_logprobs


def load_prompt_template(strategy: str) -> str:
    """Load prompt template from file.
    
    Args:
        strategy: Name of the strategy (corresponds to prompt filename)
        
    Returns:
        Prompt template string
    """
    project_root = Path(__file__).parent.parent
    prompt_path = project_root / "prompts" / f"{strategy}.txt"
    
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
    
    with open(prompt_path, 'r', encoding='utf-8') as f:
        return f.read().strip()


def format_prompt(template: str, question: str, choices: list, original_answer: Optional[str] = None) -> str:
    """Format prompt template with question and choices.
    
    Args:
        template: Prompt template string with {question} and {choices} placeholders
        question: The question text
        choices: List of choice strings
        original_answer: Optional original answer to include in template
        
    Returns:
        Formatted prompt string
    """
    choices_text = "\n".join([f"{chr(65 + i)}. {choice}" for i, choice in enumerate(choices)])
    
    if original_answer is not None:
        return template.format(question=question, choices=choices_text, original_answer=original_answer)
    else:
        return template.format(question=question, choices=choices_text)


def parse_json_response(response: str) -> Dict[str, Any]:
    """Parse JSON from LLM response, handling common formatting issues.
    
    Args:
        response: Raw response string from LLM
        
    Returns:
        Parsed JSON dictionary
        
    Raises:
        ValueError: If JSON cannot be parsed
    """
    json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
    if json_match:
        response = json_match.group(1)
    
    json_match = re.search(r'\{.*\}', response, re.DOTALL)
    if json_match:
        response = json_match.group(0)
    
    try:
        return json.loads(response)
    except json.JSONDecodeError as e:
        response = re.sub(r',\s*}', '}', response)
        response = re.sub(r',\s*]', ']', response)
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            raise ValueError(f"Failed to parse JSON from response: {e}\nResponse: {response}")


def _get_default_json(strategy: str, choices: list) -> Dict[str, Any]:
    """Get default JSON structure for a strategy when parsing fails.
    
    Args:
        strategy: Strategy name
        choices: List of choice strings
        
    Returns:
        Default JSON dictionary that will score as 0
    """
    if strategy in ("normal", "normal_variation", "normal_negative", "answer_until_correct", "self_refine", "repeat"):
        return {"answer": "ABSTAIN" if strategy == "normal_negative" else "A", "explanation": "ERROR"}
    elif strategy == "confidence":
        return {"answer": "A", "confidence": 1, "explanation": "ERROR"}
    elif strategy in ("elimination", "elimination_negative"):
        return {"eliminated": [], "explanation": "ERROR"}
    elif strategy == "personal_point":
        num_choices = len(choices)
        if num_choices > 0:
            uniform_weight = 1.0 / num_choices
            allocations = {chr(65 + i): uniform_weight for i in range(num_choices)}
        else:
            allocations = {}
        return {"allocations": allocations, "explanation": "ERROR"}
    else:
        return {"answer": "A", "explanation": "ERROR"}


async def run_llm_with_prompt(
    state: TaskState,
    generate: Generate,
    prompt_template: str,
    json_output: Optional[Dict[str, Any]] = None,
    strategy: Optional[str] = None,
    original_answer: Optional[str] = None
) -> Tuple[TaskState, Dict[str, Any]]:
    """Run LLM with formatted prompt and parse JSON response.
    
    Retries up to 3 times if JSON parsing fails. If all attempts fail,
    returns a default JSON structure that will score as 0.
    
    Args:
        state: Current task state
        generate: Generate function to call the model
        prompt_template: Prompt template string (will be formatted with question/choices)
        json_output: Optional pre-parsed JSON (if provided, skips LLM call)
        strategy: Strategy name (used to determine default JSON format on failure)
        original_answer: Optional original answer to include in prompt template
        
    Returns:
        Tuple of (updated state, parsed JSON dictionary)
    """
    if json_output is not None:
        return state, json_output
    
    question = state.user_prompt.text
    choices = [c.value for c in state.choices]
    formatted_prompt = format_prompt(prompt_template, question, choices, original_answer)
    
    original_state = state
    max_attempts = 3
    
    for attempt in range(max_attempts):
        current_state = original_state if attempt > 0 else state
        
        current_prompt = formatted_prompt
        
        current_state.user_prompt.text = current_prompt
        # CS 4650 fix (not in the paper's code): generate() appends each reply to
        # state.messages, and the original never removed them, so every retry (and
        # every later answer_until_correct attempt) showed the model its own earlier
        # replies after the prompt, and it chatted instead of answering in JSON.
        # Each call now sees only the current prompt.
        current_state.messages = [m for m in current_state.messages if m.role != "assistant"]
        current_state = await generate(current_state)

        response_text = current_state.output.completion
        # Solvers later overwrite output.completion with the parsed answer, and the
        # history is reset above, so keep every raw reply here for analysis.
        current_state.metadata.setdefault('raw_outputs', []).append(response_text)
        try:
            parsed_json = parse_json_response(response_text)
            
            if not hasattr(current_state, 'metadata'):
                current_state.metadata = {}
            current_state.metadata['parsed_json'] = parsed_json

            # CS 4650 addition: the model's probability for each answer letter.
            if strategy in LOGPROB_STRATEGIES:
                answer = parsed_json.get("answer") if isinstance(parsed_json, dict) else None
                current_state.metadata['answer_logprobs'] = safe_answer_logprobs(
                    current_state.output, response_text, answer, len(choices), str(current_state.model)
                )

            return current_state, parsed_json
        except ValueError as e:
            continue

    default_json = _get_default_json(strategy, choices)

    if not hasattr(state, 'metadata'):
        state.metadata = {}
    state.metadata['parsed_json'] = default_json
    state.metadata['parse_failed'] = True
    if strategy in LOGPROB_STRATEGIES:
        state.metadata['answer_logprobs'] = {
            "found": False, "note": "no reply parsed as JSON; the default answer was used"
        }

    return state, default_json

