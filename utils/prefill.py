"""Response prefill and stop sequences (CS 4650 addition; main.py --prefill, on by default).

Base (non-instruct) models don't answer the paper's prompt: they copy the format
template ("answer": "A" | "B" | ...), which never parses, and then keep writing
until max_tokens. To keep the base-vs-instruct comparison fair, the same fix
applies to every model, and the prompt text is unchanged:

1. Prefill: the assistant's reply starts with the opening of the JSON the scheme
   expects (PREFILLS), sent as a final assistant message the model continues.
   run_llm_with_prompt puts the prefill back in front of the reply before
   parsing, so metadata["raw_outputs"] and the CSVs' raw_text hold the whole
   JSON. Providers return only the continuation, and its log-probs, so log-prob
   alignment starts after the prefill (see utils/answer_logprobs.py).
2. Stop sequences (STOP_SEQS): stop at the end of the JSON object, and at the
   chat template's end-of-turn tokens.

A bare "}" is not a safe JSON-end stop: none of our schemes' JSON nests braces,
but 14 of 1,000 questions in each dataset contain "}" (LaTeX such as MgBr_{2}),
and an explanation quoting one would be cut off. So we stop on '"}' (the last
value is a string, as in every scheme's template, written on one line) and
"\\n}" (the object closed on its own line, as in the template). A compact object
ending in a number or list (... 3}) doesn't match; the model then stops at its
end-of-turn token or max_tokens, as before.

Provider support:
  - hf: Inspect's hf provider always ends the prompt with a new assistant turn,
    which would close the prefill message. patch_hf_provider() makes it
    continue a final assistant message instead (identical to transformers'
    apply_chat_template(continue_final_message=True) for Qwen). Stop strings
    go to transformers' StopStringCriteria, which keeps the stop string in the
    reply.
  - vllm: Inspect already sends continue_final_message=True when the last
    message is from the assistant. vllm_extra_body() asks vLLM to keep the stop
    string in the reply (by default the OpenAI API drops it, and the JSON would
    lose its closing brace) and to stop at the end-of-turn token ids (vLLM
    matches stop strings against text with special tokens removed).
"""

from typing import Optional

PREFILLS = {
    "normal": '{"answer": "',
    "normal_negative": '{"answer": "',
    "confidence": '{"answer": "',
    "answer_until_correct": '{"answer": "',
    # Not '{"eliminated": [': Qwen's tokenizer writes a quoted list as the token ' ["',
    # so a prefill ending in ' [' leads models to write bare letters ([A, C]),
    # numbers or [""], which don't parse (main_500 grid, 2026-12-11).
    "elimination": '{"eliminated":',
}
JSON_END_STOPS = ["\n}", '"}']
SPECIAL_STOPS = ["<|im_end|>", "<|endoftext|>"]
STOP_SEQS = JSON_END_STOPS + SPECIAL_STOPS

_enabled = False


def set_enabled(flag: bool) -> None:
    """Called by the task (main.py) with its --prefill setting."""
    global _enabled
    _enabled = bool(flag)


def prefill_for(strategy: Optional[str]) -> Optional[str]:
    """The prefill for a scheme, or None (prefill off, or a scheme without one)."""
    return PREFILLS.get(strategy) if _enabled else None


def patch_hf_provider() -> None:
    """Make Inspect's hf provider continue a final assistant message (the prefill).

    Without this, hf_chat applies the chat template with add_generation_prompt=True,
    which closes the prefill message with <|im_end|> and opens an empty new turn.
    Patched at runtime; Inspect's files are unchanged.
    """
    from inspect_ai.model._providers.hf import HuggingFaceAPI

    if getattr(HuggingFaceAPI.hf_chat, "_cs4650_prefill", False):
        return
    original = HuggingFaceAPI.hf_chat

    def hf_chat(self, messages, tools):
        if messages and messages[-1].role == "assistant":
            # The prompt up to and including the opening of the assistant turn,
            # then the prefill, left open for the model to continue.
            return original(self, messages[:-1], tools) + messages[-1].text
        return original(self, messages, tools)

    hf_chat._cs4650_prefill = True
    HuggingFaceAPI.hf_chat = hf_chat


def vllm_extra_body(model_name: str) -> dict:
    """vLLM request options: keep the stop string, stop at end-of-turn token ids."""
    from transformers import AutoTokenizer

    vocab = AutoTokenizer.from_pretrained(model_name).get_vocab()
    return {
        "include_stop_str_in_output": True,
        "stop_token_ids": [vocab[s] for s in SPECIAL_STOPS if s in vocab],
    }
