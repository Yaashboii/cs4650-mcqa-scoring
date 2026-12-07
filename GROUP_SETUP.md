# CS 4650 group project: setup

This repo is a copy of the code from *Check The Scoreboard* (Balepur et al., EMNLP 2026),
plus our additions: `scripts/prepare_data.py`, `scripts/extract_results.py`,
`data/smoke/sample_5.jsonl`, `requirements-local.txt` and this file. The paper's
code is unchanged except for one bug fix, described under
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

It should end with `Results saved to results/smoke/smoke/mockllm_model/normal.pkl`.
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

Re-running the same `(run_name, dataset, model, strategy)` is skipped if results exist;
delete the `.pkl` under `results/` to redo one.

## 5. Extract results to CSV

```bash
python scripts/extract_results.py              # every log in logs/
python scripts/extract_results.py --run smoke  # one run_name
```

This writes `extracted/<run_name>/<dataset>/<model>/<strategy>.csv`, one row per
question: `question_id` (the dataset's own id), `gold`, every parsed JSON field
as `json_<key>`, `raw_text` (what the model actually wrote), `n_model_calls`,
`parse_failed`, `score`. For `answer_until_correct` each attempt *k* also gets
`attempt_k_answer`, `attempt_k_raw` and `attempt_k_parse_failed`.

Use these CSVs, not `output.completion` in the logs: the solvers overwrite
`output.completion` (and the model-call records in the log) with the parsed
answer, so the log only shows e.g. `"A"`, not the model's text.

## Changes to the paper's code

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
