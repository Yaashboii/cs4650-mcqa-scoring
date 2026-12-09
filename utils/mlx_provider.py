"""Inspect model provider for local MLX-LM models."""

from __future__ import annotations

import time
from typing import Any

from inspect_ai._util.constants import DEFAULT_MAX_TOKENS
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessage,
    ChatMessageAssistant,
    GenerateConfig,
    Logprob,
    Logprobs,
    ModelAPI,
    ModelOutput,
    ModelUsage,
    TopLogprob,
    modelapi,
)
from inspect_ai.tool import ToolChoice, ToolInfo

# End-of-turn tokens of Qwen's chat template. mlx_lm only stops at the ids in the
# model's config (base Qwen2.5: <|endoftext|> only), and stop strings are matched
# against text with special tokens removed, so both are added as stop token ids,
# as main.py does for vllm.
END_OF_TURN_TOKENS = ["<|im_end|>", "<|endoftext|>"]


class MLXAPI(ModelAPI):
    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        config: GenerateConfig = GenerateConfig(),
        **model_args: Any,
    ):
        super().__init__(model_name, base_url, api_key, config=config)

        import mlx.core as mx
        from mlx_lm import load

        self.mx = mx
        self.model, self.tokenizer, model_config = load(
            model_name, lazy=False, return_config=True, **model_args
        )
        if model_config.get("quantization") or model_config.get("quantization_config"):
            raise ValueError("mlx/ requires an unquantized Hugging Face model repository")
        self.model.set_dtype(mx.bfloat16)
        self.model.eval()

        from transformers import GenerationConfig

        try:
            self.generation_config = GenerationConfig.from_pretrained(model_name)
        except OSError:
            self.generation_config = GenerationConfig()
        vocab = self.tokenizer.get_vocab()
        self.stop_token_ids = set(self.tokenizer.eos_token_ids) | {
            vocab[token] for token in END_OF_TURN_TOKENS if token in vocab
        }

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        if tools:
            raise NotImplementedError("The mlx/ provider does not support Inspect tools")

        from mlx_lm.models.cache import make_prompt_cache
        from mlx_lm.sample_utils import greedy_sampler, make_sampler
        messages = [{"role": message.role, "content": message.text} for message in input]
        continues_assistant = bool(messages and messages[-1]["role"] == "assistant")
        template_args = {"continue_final_message": True} if continues_assistant else {
            "add_generation_prompt": True
        }
        prompt_tokens = self.tokenizer.apply_chat_template(
            messages, tokenize=True, **template_args
        )
        prompt = self.mx.array(prompt_tokens)
        max_tokens = config.max_tokens
        if max_tokens is None:
            max_tokens = self.max_tokens()
        assert max_tokens is not None

        temperature = config.temperature if config.temperature is not None else 0.0
        generation_config = self.generation_config
        # None in base models' generation configs (transformers 5): no penalty.
        repetition_penalty = generation_config.repetition_penalty or 1.0
        top_p = config.top_p if config.top_p is not None else generation_config.top_p
        top_k = config.top_k if config.top_k is not None else generation_config.top_k
        sampler = make_sampler(
            temp=temperature,
            top_p=top_p or 0.0,
            top_k=top_k or 0,
        )
        stop_seqs = config.stop_seqs or []
        text = ""
        completion: str | None = None  # set when a stop string cuts the reply
        generated_ids: list[int] = []
        logprob_content: list[Logprob] = []
        top_count = max(config.top_logprobs or 1, 1)

        start = time.monotonic()
        stop_reason = "max_tokens"
        cache = make_prompt_cache(self.model)
        logits = self.model(prompt[None, :], cache=cache)
        self.mx.eval(logits)

        for _ in range(max_tokens):
            raw_logits = logits[:, -1, :].astype(self.mx.float32)
            token_logprobs = raw_logits - self.mx.logsumexp(
                raw_logits, axis=-1, keepdims=True
            )

            sampling_logits = raw_logits
            if repetition_penalty != 1.0:
                context = list(set(prompt_tokens + generated_ids))
                indices = self.mx.array(context)[None, :]
                selected = self.mx.take_along_axis(sampling_logits, indices, axis=-1)
                adjusted = self.mx.where(
                    selected < 0,
                    selected * repetition_penalty,
                    selected / repetition_penalty,
                )
                sampling_logits = self.mx.put_along_axis(
                    sampling_logits, indices, adjusted, axis=-1
                )

            sampling_logprobs = sampling_logits - self.mx.logsumexp(
                sampling_logits, axis=-1, keepdims=True
            )
            next_token = sampler(sampling_logprobs)
            self.mx.eval(next_token, token_logprobs)
            token_id = int(next_token.item())
            generated_ids.append(token_id)

            if config.logprobs:
                flat_logprobs = token_logprobs[0]
                k = min(top_count, flat_logprobs.shape[-1])
                indices = self.mx.argpartition(
                    flat_logprobs, flat_logprobs.shape[-1] - k
                )[-k:]
                values = flat_logprobs[indices]
                order = self.mx.argsort(values)[::-1]
                indices = indices[order]
                values = values[order]
                token_ids = indices.tolist()
                token_values = values.tolist()
                alternatives = []
                for alternative_id, value in zip(token_ids, token_values):
                    token = self.tokenizer.convert_ids_to_tokens(int(alternative_id))
                    alternatives.append(
                        TopLogprob(
                            token=token,
                            logprob=float(value),
                            bytes=[ord(char) for char in token],
                        )
                    )
                generated_token = self.tokenizer.convert_ids_to_tokens(token_id)
                logprob_content.append(
                    Logprob(
                        token=generated_token,
                        logprob=float(token_logprobs[0, token_id].item()),
                        bytes=[ord(char) for char in generated_token],
                        top_logprobs=alternatives,
                    )
                )

            if token_id in self.stop_token_ids:
                stop_reason = "stop"
                break

            if stop_seqs:
                previous = text
                text = self.tokenizer.decode(
                    generated_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                # A stop string can end inside the last token (e.g. the token
                # '"}\n' for the stop '"}'): search the new text, not only the end,
                # and cut after the earliest match, keeping the stop string (as
                # vllm's include_stop_str_in_output and hf's stop strings do).
                ends = []
                for stop in stop_seqs:
                    found = text.find(stop, max(len(previous) - len(stop) + 1, 0))
                    if found != -1:
                        ends.append(found + len(stop))
                if ends:
                    completion = text[: min(ends)]
                    stop_reason = "stop"
                    break

            logits = self.model(next_token.reshape(1, 1), cache=cache)

        if completion is None:
            completion = self.tokenizer.decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        choice = ChatCompletionChoice(
            message=ChatMessageAssistant(
                content=completion, model=self.model_name, source="generate"
            ),
            stop_reason=stop_reason,
            logprobs=Logprobs(content=logprob_content) if config.logprobs else None,
        )
        input_count = len(prompt_tokens)
        output_count = len(generated_ids)
        return ModelOutput(
            model=self.model_name,
            choices=[choice],
            usage=ModelUsage(
                input_tokens=input_count,
                output_tokens=output_count,
                total_tokens=input_count + output_count,
            ),
            time=time.monotonic() - start,
        )

    def max_tokens(self) -> int | None:
        return DEFAULT_MAX_TOKENS

    def max_connections(self) -> int:
        return 1

    def collapse_user_messages(self) -> bool:
        return True

    def close(self) -> None:
        self.model = None
        self.tokenizer = None
        self.mx.clear_cache()


@modelapi(name="mlx")
def mlx_provider() -> type[ModelAPI]:
    try:
        import mlx_lm  # noqa: F401
    except ImportError as ex:
        raise ImportError("Install mlx-lm to use the mlx/ provider") from ex
    return MLXAPI