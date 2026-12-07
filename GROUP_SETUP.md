# CS 4650 group project: setup

This repo is a copy of the code from *Check The Scoreboard* (Balepur et al., EMNLP 2026),
plus our additions: `scripts/prepare_data.py`, `data/smoke/sample_5.jsonl`,
`requirements-local.txt` and this file. The paper's code is otherwise unchanged.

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
