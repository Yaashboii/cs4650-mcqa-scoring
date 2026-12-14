# CS 4650 group project: setup

This repo is a copy of the code from *Check The Scoreboard* (Balepur et al., EMNLP 2026),
plus our additions: `scripts/prepare_data.py`, `scripts/run_grid.py`,
`scripts/extract_results.py`, `scripts/check_logprobs.py`,
`utils/answer_logprobs.py`, `data/smoke/sample_5.jsonl`,
`requirements-local.txt` and this file. Our changes to the paper's code
(a retry bug fix, generation settings, answer-letter log-probs, not saving
failed runs, small result markers instead of pickles, response prefill and
stop sequences, reply validation, errored questions no longer failing a run)
are listed under
[Changes to the paper's code](#changes-to-the-papers-code). Prompts and scorers
are untouched.

## 1. Environment (Python 3.11)

The paper's `pip install -e .` fails (its `pyproject.toml` has no package layout),
so install the dependencies directly with [uv](https://docs.astral.sh/uv/):

```bash
uv venv -p 3.11 .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
uv pip install -r pyproject.toml
uv pip install -r requirements-local.txt
```

## 2. Build the datasets

```bash
python scripts/prepare_data.py
```

This writes `data/arc_challenge/test_1000.jsonl` and `data/mmlu/test_1000.jsonl`
(seed 42). Each dataset must stay in its own folder: results are named after the
parent folder, so two files in one folder would overwrite each other's results.

## 3. Smoke test with no model (checks the install)

```bash
python main.py --strategy normal --dataset data/smoke/sample_5.jsonl --model mockllm/model --run_name smoke
```

It should end with `Results saved to results/smoke/smoke/mockllm_model/normal.json`.
The score is 0 because the mock model doesn't answer; that's expected.

## 4. First real run

```bash
python main.py --strategy normal --dataset data/arc_challenge/test_1000.jsonl \
  --model hf/Qwen/Qwen2.5-0.5B-Instruct --limit 20 --run_name smoke
```

Then open the logs to read what the model actually wrote:

```bash
inspect view
```

## Scheme flags we use

| Scheme | `--strategy` |
| --- | --- |
| Number Right | `normal` |
| Negative Marking | `normal_negative` |
| Elimination | `elimination` |
| Confidence-Based Marking | `confidence` |
| Answer Until Correct | `answer_until_correct` |

Re-running the same `(run_name, dataset, model, strategy)` is skipped if its marker
`results/<run_name>/<dataset>/<model>/<strategy>.json` exists; delete that file to
redo one. The marker is small (status, metrics, path of the log); the full
results are the `.eval` log in `logs/`.

## 5. Run the full grid

`scripts/run_grid.py` runs all 80 combinations (8 models x 2 datasets x 5
schemes) under run_name `main`, smallest model first. Each combination is a
separate `main.py` run, so one failure doesn't stop the rest.

```bash
python scripts/run_grid.py --dry_run                 # list what would run / is already done
python scripts/run_grid.py --provider mlx            # all of it, on Apple Silicon
python scripts/run_grid.py --provider vllm           # all of it, on a Linux GPU machine
python scripts/run_grid.py --models 0.5B-Instruct --datasets arc_challenge --strategies normal confidence
```

- `--provider hf|vllm|mlx` sets the model-string prefix. `hf` works on CPU but
  is very slow; use `vllm` on a Linux GPU or `mlx` on Apple Silicon.
- `main.py` also accepts `--provider mlx --model Qwen/Qwen2.5-1.5B-Instruct`;
  prefixed model strings such as `mlx/Qwen/Qwen2.5-1.5B-Instruct` continue to work.
- `--models` takes `0.5B`, `0.5B-Instruct`, ... `7B-Instruct`. `--datasets` takes
  `arc_challenge`, `mmlu` or a path. `--strategies` takes the scheme flags.
- Restarting: runs whose `results/main/.../<scheme>.json` marker exists are
  skipped, so after a crash or Ctrl-C just rerun the same command. Failed runs
  have no marker and are retried.
- Before the first grid run on any backend, do [section 7](#7-verifying-a-new-backend).
- `--limit N` requires a `--run_name` other than `main`, because `results/` paths
  don't record the limit, so a 5-question run would otherwise count as the full run.
- It ends with a done / failed / skipped summary and exits non-zero if anything failed.

## 6. Extract results to CSV

```bash
python scripts/extract_results.py              # every log in logs/
python scripts/extract_results.py --run smoke  # one run_name
```

This writes `extracted/<run_name>/<dataset>/<model>/<strategy>.csv`, one row per
question: `question_id` (the dataset's own id), `gold`, every parsed JSON field
as `json_<key>`, `raw_text` (what the model actually wrote), `n_model_calls`,
`parse_failed`, `parse_errors` (why each rejected reply was rejected),
`errored`, `score`. **`errored` True means the question raised an error** (after
Inspect's 5 retries). Its `score` is left empty, and Inspect leaves it out of
the run's mean, so don't count it as a 0. `main.py` prints a warning, and the
`results/` marker has `errored_samples`. For `answer_until_correct` each attempt *k* also gets
`attempt_k_answer`, `attempt_k_raw` and `attempt_k_parse_failed`.

For `normal`, `normal_negative` and `confidence` there are also the model's
answer-letter probabilities: `p_A`…`p_E`, `p_chosen`, `letter_mass`,
`logprob_found`, `logprob_note`. For `confidence`, also the probabilities of
the three confidence levels at the digit the model wrote: `p_conf_1`,
`p_conf_2`, `p_conf_3` (renormalized over 1-3), `conf_logprob_found`,
`conf_logprob_note`. See "Log-probs" under
[Changes to the paper's code](#changes-to-the-papers-code).

## 7. Verifying a new backend

Do this before **any** grid run on a backend that hasn't been verified on that
machine (vllm, mlx, a new GPU box). The log-probs are only trustworthy if the
values are read at the right token, and that depends on how the backend
reports tokens. A wrong backend could fill 48 runs with bad probabilities.

```bash
# 1. three questions each for the answer letter and the confidence digit
python main.py --strategy normal --dataset data/arc_challenge/test_1000.jsonl \
  --model <provider>/Qwen/Qwen2.5-0.5B-Instruct --limit 3 --run_name backendtest
python main.py --strategy confidence --dataset data/arc_challenge/test_1000.jsonl \
  --model <provider>/Qwen/Qwen2.5-0.5B-Instruct --limit 3 --run_name backendtest
# 2. compare the stored probabilities with a direct transformers computation
python scripts/check_logprobs.py --run backendtest --strategy normal
python scripts/check_logprobs.py --run backendtest --strategy confidence
```

Both must print `PASS`. Also check that the backend supports `--prefill` (on by
default): in `python scripts/extract_results.py --run backendtest`, every
`raw_text` must start with `{"answer": "` followed directly by a letter, end with
the closing `}` of the JSON, and have `parse_failed` False. If the reply repeats
the prefill, or loses its closing `"}`, the backend doesn't continue the final
assistant message or drops stop strings; see "Response prefill" below. Notes:

- It works with any provider prefix (`hf/`, `vllm/`, `mlx/`, ...). If the
  backend's model name isn't a model transformers can load (e.g. an MLX
  conversion like `mlx-community/...-4bit`), add `--reference Qwen/Qwen2.5-0.5B-Instruct`.
- Quantized models (e.g. 4-bit MLX) really do have different probabilities,
  so a FAIL there may be the quantization, not a bug. Verify the backend with a
  full-precision model first. If you then run quantized models, say so in the
  report.
- On `FAIL` with values not found, read `logprob_note` / `conf_logprob_note` in
  `python scripts/extract_results.py --run backendtest`. On `FAIL` with large
  differences, don't start the grid; the values are being read wrongly.

Use these CSVs, not `output.completion` in the logs: the solvers overwrite
`output.completion` (and the model-call records in the log) with the parsed
answer, so the log only shows e.g. `"A"`, not the model's text. Likewise, the
logged *inputs* of model calls point at the prompt message the solver keeps
editing, so in `answer_until_correct` every call appears to have the last
attempt's feedback, even call 1.

## Changes to the paper's code

**`utils/mlx_provider.py`: local Apple Silicon inference through Inspect's
`mlx/` provider.** Install `mlx-lm` from `requirements-local.txt`, then use
model strings such as `mlx/Qwen/Qwen2.5-1.5B-Instruct` (or `--provider mlx`
with an unprefixed model name). Inspect 0.3.132 does not include an MLX
provider, so this module registers one with `@modelapi(name="mlx")` when
`main.py` imports it.

The provider loads the original Hugging Face model repository with MLX-LM,
rejects quantized checkpoints, and casts floating-point weights to bfloat16.
It applies the tokenizer's chat template, honors `max_tokens`, and uses greedy
decoding at temperature 0. It returns Inspect's normal `Logprob` and
`TopLogprob` records for each generated token. `Logprob.token` contains the
generated byte-level BPE token, while top-20 alternatives contain the raw model
distribution; the existing parser supports this alongside Inspect's `hf/`
representation. Qwen's generation-config repetition penalty is applied to raw
logits for token selection, while saved log-probs remain the unmodified model
distribution. Inspect tools are not supported by this provider.
It stops at the `<|im_end|>` and `<|endoftext|>` token ids for every model
(mlx_lm alone stops base models only at `<|endoftext|>`, and stop strings are
matched against text with special tokens removed). Stop strings are found
anywhere in the new text, including in the middle of a token such as `"}\n`;
the reply is cut right after the stop string, which it keeps, as with vllm.

**`utils/prompt_utils.py`, `run_llm_with_prompt`: retries no longer see the
model's earlier replies.** In the original, Inspect's `generate()` appends each
reply to the chat history and nothing removed it. So whenever a reply failed to
parse as JSON, the retry showed the model `[prompt, its own failed reply]`, and
each `answer_until_correct` attempt also carried every earlier reply. In our
2026-12-07 smoke run, Qwen2.5-0.5B-Instruct answered the old replies
conversationally ("I apologize for the oversight…", "No problem at all! If you
have any more questions, feel free to ask."), so retries almost never parsed,
fell back to the default answer marked `ERROR`, and scored 0. It also made each
call slower as the history grew.

The fix removes assistant messages before every call, so each call sees only
the current prompt. Because the history is no longer kept, each raw reply is
also saved to `metadata["raw_outputs"]` for `extract_results.py`.

Effect: only questions that needed a retry change. Questions whose first reply
parsed are scored exactly as before. When comparing with the paper's numbers,
note that the paper's public code has the original behaviour, so its results
may include this effect (strong API models rarely need a retry, so likely less).

**`main.py`: new `--temperature` (default 0) and `--max_tokens` (default 512)
flags**, passed to Inspect's `eval()`. The paper's code set neither, so:

- Qwen sampled with its own defaults (`do_sample: true`, temperature 0.7,
  top-p 0.8, from the model's `generation_config.json`), and identical prompts
  got different replies. With temperature 0, decoding is greedy, so runs are
  reproducible up to floating-point noise from batching: the model handles
  several questions in one padded batch, and that can flip a near-tie between
  two tokens. In our test (same 3 questions, run twice), 2 replies were
  identical and 1 diverged after 219 characters of its explanation. All answers
  were the same. For bit-exact runs, use batch size 1 (Inspect's
  `max_connections=1`), which is much slower.
- Replies could run to 2048 tokens (Inspect's hf default). 512 is plenty for the
  JSON answer plus explanation and stops rambling replies from wasting time.

With the `hf/` provider, temperature 0 is sent as `top_k=1` instead.
Inspect's hf provider always sets `do_sample=True`, and transformers rejects
`temperature=0` while sampling (`ValueError: temperature (=0.0) has to be a
strictly positive float`). Sampling from only the single most likely token is
greedy decoding. Other providers (`vllm/`, APIs) get `temperature=0` directly.
To reproduce the paper's sampling behaviour, run with `--temperature 0.7`.

**Log-probs of the answer letter (`normal`, `normal_negative`, `confidence`).**
For these schemes `main.py` requests log-probs (top 20 per token), and
`utils/answer_logprobs.py` finds the token where the model writes the letter in
`"answer": "..."`. It saves the result in `metadata["answer_logprobs"]`:
`letter_probs` (each choice letter's probability, renormalized over the valid
letters), `p_chosen`, `letter_mass` (share of the top-20 probability that fell on
valid letters), the raw `top_logprobs` at that position, `found` and a `note`
explaining any problem. `extract_results.py` turns these into the `p_A`…`p_E`,
`p_chosen`, `letter_mass`, `logprob_found` and `logprob_note` columns. Scores are
unaffected. Details:

- Qwen's tokenizer writes the letter as its own token (`A`) right after ` "`,
  and `ABSTAIN` starts with the token `AB` at that position. So in
  `normal_negative` the probability missing from `letter_mass` is mostly the
  model leaning towards abstaining (`AB` in `top_logprobs`). For abstentions,
  `p_*` is still filled in (the letter distribution where it abstained), but
  `logprob_found` is False.
- Providers report tokens differently (hf: byte-level BPE strings and the most
  likely token rather than the one generated; vllm: plain text and the generated
  token; mlx: byte-level BPE strings and the generated token). The code detects
  the format from the tokens themselves, so any provider prefix works, converts
  tokens to bytes and matches them against the reply. HF and MLX have passed
  real log-prob checks; verify any additional backend first:
  [section 7](#7-verifying-a-new-backend).
- Confidence digits: for the `confidence` scheme, `extract_results.py` reads
  the same way the probabilities of `1`, `2`, `3` at the digit in
  `"confidence": N` (Qwen writes the digit as its own token after a space
  token), from the log-probs stored in the `.eval` log. Nothing extra is stored
  during the run.
- Precision: models run in bfloat16 (the default for both providers), so stored
  probabilities differ from exact float32 ones by up to about 0.03 when the
  model isn't near-certain. They come from the same computation that produced
  the answer and the stated confidence.
- Cost: log-probs are stored for every token, which makes logs about 20x
  larger: roughly 80 MB per 1,000-question run in `logs/`, so about 4 GB for
  the 48 log-prob runs. With `--provider hf` on a GPU, keeping every step's
  logits also needs a lot of memory (roughly 0.3 to 0.6 MB per generated token
  per question in a batch), so prefer vllm.

**`main.py`: failed evaluations are no longer saved as results.** `eval()`
reports a failure (e.g. a model that won't load) as a log with status
`error` instead of raising. The original saved it to `results/` anyway, and
the skip check then treated the failed run as finished, so it was never
retried. Now `main.py` prints the error and exits with code 1 without saving.

**`main.py --prefill` (on by default): response prefill and stop sequences
(`utils/prefill.py`).** Base (non-instruct) models don't answer the paper's
prompt. On 2026-12-07, Qwen2.5-0.5B (base) copied the format template
(`"answer": "A" | "B" | ...`), which never parses, then wrote ` Crimea` on
repeat until the 512-token cap. All 3 questions in `normal` and `confidence`
fell back to the default answer, with no log-probs, at about 7 minutes per
call on CPU. The fix applies to **all 8 models**, so the base-vs-instruct
comparison stays fair, and the prompt text is unchanged:

1. **Prefill:** the assistant's reply starts with the opening of the JSON the
   scheme expects, and the model continues it. That is `{"answer": "` for
   `normal`, `normal_negative`, `confidence` and `answer_until_correct`, and
   `{"eliminated":` for `elimination`. The prefill is put back in front of
   the reply before parsing, so `metadata["raw_outputs"]` and the CSVs'
   `raw_text` hold the whole JSON. It is also saved in `metadata["prefill"]`.
   Providers return log-probs only for the continuation, and the log-prob code
   accounts for that.

   The elimination prefill ends before the `[` on purpose. Qwen's tokenizer
   writes a quoted list as the single token ` ["`, so a prefill ending in ` [`
   (what the `main_500` grid used) cuts that token in half. Models then wrote
   bare letters (`[A, C, D]`), numbers (`[1, 2, 3]`) or `[""]`, none of which
   parse: up to 99.8% of elimination replies failed (7B-Instruct). With
   `{"eliminated":`, all four 0.5B/1.5B models wrote valid letter lists on 6
   test questions. The 16 elimination runs were redone as `main_500_elimfix`;
   don't use the elimination CSVs in `main_500`.
2. **Stop sequences:** `"}` and `
}` (the end of the JSON object), plus
   `<|im_end|>` and `<|endoftext|>`. A bare `}` would be unsafe: none of the
   schemes' JSON nests braces, but 14 of 1,000 questions in each dataset
   contain `}` (LaTeX such as `MgBr_{2}`), and an explanation quoting one would
   be cut off. Not caught: JSON that ends in a number or list, such as `... 3}`,
   or ` }` with a space. Those replies stop at the end-of-turn token or at
   `max_tokens`, as before.

`--no-prefill` restores the paper's behaviour. The setting is recorded in each
log as the task argument `prefill`. Results of the 3-question test (ARC, greedy):

| | parse failures | answer letter / confidence digit found |
| --- | --- | --- |
| base 0.5B, `normal`, before → after | 3/3 → 0/3 | 0/3 → 3/3 |
| base 0.5B, `confidence`, before → after | 3/3 → 0/3 | 0/3 → 3/3 both |
| base 0.5B, `elimination`, after | run fails, see below | (no log-probs) |
| instruct 0.5B, `normal` / `confidence` | 0 → 0, same answers and confidence | 3/3 → 3/3 |

Base calls dropped from about 7 minutes (512 tokens) to about 40 seconds.
Effects on instruct models: the JSON becomes a single compact line instead
of a ```` ```json ```` block, and the explanations are shorter. In
`confidence`, p_chosen moved by +0.02 to +0.03, because the text before the
letter differs. In `elimination`, 2 of 3 answers changed (all scored 0 both
ways), and one reply was `{"eliminated": [""], "explanation": ""}`.

**`elimination` on base models:** after `[` the base model writes numbers
(`{"eliminated": [1, 2, 3, 4, 5], ...}`). That is valid JSON, so the paper's
code didn't retry it, and its solver crashed on it (`", ".join(eliminated)` in
`solvers/elimination_solver.py`), failing the whole run. Three worked examples
as earlier chat turns didn't fix it (replies `[""]`, `[""]`, `[1, 2]`); we
didn't adopt few-shot. Reply validation (below) now turns such replies into
parse failures, so base `elimination` mostly scores as the default, and nothing
crashes.

Provider support:

- `hf/`: Inspect's hf provider always ends the prompt with a new assistant
  turn, which would close the prefill message. `utils/prefill.py` wraps
  `HuggingFaceAPI.hf_chat` at runtime (Inspect's files are unchanged) so that a
  final assistant message is continued instead. For Qwen, the result is
  identical to transformers' `apply_chat_template(continue_final_message=True)`.
  Stop strings go to transformers' `StopStringCriteria`, which keeps them in the
  reply. Tested for real.
- `vllm/`: Inspect already sends `continue_final_message: true` and
  `add_generation_prompt: false` when the last message is from the assistant.
  `main.py` adds `include_stop_str_in_output: true`, because by default the
  OpenAI API drops the stop string and the JSON would lose its `"}`. It also
  adds `stop_token_ids` for `<|im_end|>` and `<|endoftext|>`, since vLLM matches
  stop strings against text with special tokens removed. Tested only against a
  fake vLLM server: the request had all of these fields, and a vLLM-style
  reply parsed with letter and digit found. **Run section 7 on the GPU machine
  before the grid.**
- An `mlx/` provider needs to:
  1. Continue a final assistant message instead of starting a new turn, i.e.
     build the prompt with `tokenizer.apply_chat_template(messages,
     add_generation_prompt=False, continue_final_message=True)`.
  2. Return only the newly generated text, and log-probs only for the
     generated tokens.
  3. Honour Inspect's `stop_seqs` and keep the matched stop string in the
     returned text. If mlx_lm's generation loop has no stop strings, check
     the decoded text after each token.
  4. Stop at the `<|im_end|>` / `<|endoftext|>` token ids.

  Section 7 catches each of these.

**`utils/prompt_utils.py`: replies must be usable, not only valid JSON
(`validate_reply`).** In the original, any reply that parsed as JSON was
accepted, whatever its contents. A reply like `{"eliminated": [1, 2]}` or
`{"answer": null}` then crashed the solver or scorer, an answer like `"A."`
was scored as a wrong letter, and an invalid confidence such as `"high"` or `4`
was silently scored as confidence 1. For our five schemes (all 8 models), a
parsed reply is now rejected if:

- `answer` is missing or isn't one of the question's choice letters (or `ABSTAIN`
  for `normal_negative`);
- `confidence` is missing or isn't 1, 2 or 3 (an integer, or the string `"1"`,
  `"2"` or `"3"`);
- `eliminated` is missing or isn't a list of the question's choice letters (an
  empty list is valid: "eliminate nothing");
- `explanation` is present but isn't a string. This one isn't strictly needed for
  scoring, but every scorer calls `.strip()` on it, so `null` would crash.

Letters are compared after `.strip().upper()`, exactly as the scorers do, so
`" b "` is accepted. A rejected reply is handled like an unparseable one,
following the paper's own rule: retry (up to 3 calls), then the paper's default
answer, with `parse_failed` True. Each rejected reply's reason is appended to
`metadata["parse_errors"]` (CSV column `parse_errors`). Score effects: replies
that used to crash now score as the default. A non-letter answer now gets the
default instead of being marked wrong; in `normal_negative` that is ABSTAIN
(0) instead of the wrong-answer penalty. An invalid confidence now gets the
default instead of confidence 1. Other schemes (`personal_point`, etc.) are
not validated.

Test on 2026-12-07 (ARC, 3 questions, `--prefill`, greedy), run_name `base_fix2`:

| scheme | base 0.5B parse failures | instruct 0.5B parse failures | errored | letter / digit found |
| --- | --- | --- | --- | --- |
| `normal` | 0/3 | 0/3 | 0 | 3/3 both models |
| `normal_negative` | 0/3 | 0/3 | 0 | 3/3 both models |
| `elimination` | 3/3 (e.g. `[1, 2, 3]`) | 1/3 (`[""]`) | 0 | n/a |
| `confidence` | 0/3 | 0/3 | 0 | 3/3 and 3/3 both models |
| `answer_until_correct` | 0/3 | 0/3 | 0 | n/a |

In `answer_until_correct`, both models answered A on all 4 attempts after
being told A was wrong. The earlier no-prefill, sampled Instruct run did the
same, so this is the 0.5B models ignoring the feedback, not the fix.

**`main.py`: one erroring question no longer fails the whole run.** The
original passed `no_fail_on_error=True` to `eval()`, but that is the name of
Inspect's command-line flag (`--no-fail-on-error`); the Python argument is
`fail_on_error`. Inspect silently ignored the unknown name, so
`fail_on_error` stayed True. Any question that still raised after 5 retries
failed the whole run, and nothing was saved; with greedy decoding the retries
always fail the same way. Now `fail_on_error=False`: the question is recorded
as errored, the run finishes, and the question is left out of Inspect's mean.
It is flagged by the `errored` column, the `errored_samples` count in the
`results/` marker and a warning from `main.py`.

**`utils/checkpoint.py`: `results/` holds small JSON markers, not pickles.**
The paper pickled the whole Inspect log to
`results/<run>/<dataset>/<model>/<strategy>.pkl`, an uncompressed copy of the
`.eval` file in `logs/` (about 400 MB per 1,000-question run with log-probs, so
roughly 19 GB for the 48 log-prob runs). Nothing in this repo reads those
pickles: `CheckpointManager.load()` is never called, and `main.py` and
`run_grid.py` only check whether the file exists, to skip finished runs.
`extract_results.py` and `check_logprobs.py` read `logs/`. So the checkpoint is
now `<strategy>.json` (about 0.5 KB): status, sample counts, metrics, timestamps
and the path of the `.eval` log. Skipping works as before. The log path is
absolute, so it is only correct on the machine that ran it; the log's file
name (`<timestamp>_<run>_<dataset>_<model>_<strategy>.eval`) is what matters.
