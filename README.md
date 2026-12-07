# Check The Scoreboard: An Analysis of Scoring Schemes on Multiple-Choice Evaluation

This repository contains the code for our EMNLP 2026 paper **Check The Scoreboard: An Analysis of Scoring Schemes on Multiple-Choice Evaluation**.

<p align="center">
  <img src="images/teaser.png" width="90%">
</p>

(thanks gemini for the picture)

---

## 🤓 TL;DR

Multiple-choice question answering (MCQA) benchmarks in NLP use number-right scoring (accuracy), but in educational testing, the scoring scheme—the combination of the response mode models follow and the rule for grading responses—is a key design choice that dictates which abilities to reward.
We examine how alternatives to number right change what MCQA measures with six education-inspired schemes that assess abilities beyond accuracy: distractor elimination, abstention, confidence calibration, and self-correction.
On LLM benchmarks, these schemes:
1) Shift rankings of 31 LLMs beyond rephrased number right prompts;
2) Better predict the LLMs users prefer in LLM Arena; and
3) Reveal distinct model capabilities, like that GPT-5 rarely abstains and readily self-corrects, while weaker open-weight models often abstain and hesitate to eliminate choices.

## ✏️ Content
- [🗺️ Overview](#overview)
  - [Scoring Schemes](#scoring-schemes)
- [🚀 Quick Start](#quick-start)
  - [Setup](#setup)
  - [Data Format](#data-format)
  - [Running Experiments](#running-experiments)
- [🤲 Citation](#citation)
- [📧 Contact](#contact)

---

## 🗺️ Overview

A scoring scheme combines a **response mode** (how the model must answer) and a **scoring rule** (how that answer is graded). We implement each scheme as an Inspect AI prompt plus scorer, then evaluate **31 LLMs** on **1,000** questions from each of [ARC](https://allenai.org/data/arc), [MMLU](https://github.com/hendrycks/test), and [SuperGPQA](https://supergpqa.github.io/).

### Scoring Schemes

| Paper name | CLI flag | Abilities tested | Scoring rule |
| --- | --- | --- | --- |
| Number Right (NR) | `normal` | Answer accuracy | +1 if correct, 0 otherwise |
| Control Variation (NR-VAR) | `normal_variation` | Prompt sensitivity | Same as NR; prompt is rephrased |
| Negative Marking (NM) | `normal_negative` | Uncertainty, abstention | +1 correct; −1/(*n*−1) wrong; 0 if abstain |
| Elimination (ELIM) | `elimination` | Partial knowledge, eliminative reasoning | Credit for distractors eliminated; 0 if the gold choice is eliminated |
| Elimination + NM (ELIM-NM) | `elimination_negative` | Partial knowledge + abstention | +1/(*n*−1) per eliminated distractor; −1 if gold is eliminated |
| Confidence-Based Marking (CBM) | `confidence` | Discrete confidence calibration | C=1: +1 / 0; C=2: +2 / −2; C=3: +3 / −6 |
| Personal Point Allocation (PPA) | `personal_point` | Probabilistic calibration | Brier score vs. the one-hot gold |
| Answer Until Correct (AUC) | `answer_until_correct` | Self-correction, adaptability | (*r*−1)/(*n*−1), where *r* is choices left when the model is correct |
| Self-Refine (ablation) | `self_refine` | Critical self-reflection | NR scoring after one optional revision |

## 🚀 Quick Start

### Setup

Our project uses Python 3.11, with all dependencies in `pyproject.toml`. You can install them as follows:

```bash
pip install -e .
```

Afterwards, set any provider keys in the environment (read from a local `.env`). Our evaluation is implemented with `litellm`:


### File Structure

Our overall reposistory is structured as follows:

```text
mcqa-scoring
├── main.py          # evaluation entrypoint
├── prompts/         # response-mode prompts
├── scorer/          # scoring rules
├── solvers/         # Inspect AI solvers
└── utils/           # dataset loading, factory, checkpoints
```

### Data Format

Our repository accepts any multiple-choice dataset with the following fields:

| Field | Type | Example |
| --- | --- | --- |
| `question` | string | `"Which planet is closest to the Sun?"` |
| `choices` | list of strings | `["Mercury", "Venus", "Earth", "Mars"]` |
| `answer` | letter of the gold choice | `"A"` |

These can be formatted as `.json`, `.jsonl`, or `.csv`.

### Running Experiments

To run any experiment discussed in the paper, run the following script:

```bash
uv run python main.py \
  --strategy normal \
  --dataset path/to/dataset.jsonl \
  --model openai/gpt-5-2025-08-07 \
  --run_name paper_run
```

The arguments are:
- `--strategy`: scoring scheme CLI flag from the table above
- `--dataset`: path to the MCQA file
- `--model`: LiteLLM / Inspect model string
- `--run_name`: prefix for logs and checkpoints
- `--limit`: evaluate only the first *N* examples (i.e., for testing)

All logs are written by InspectAI, which can be viewed as follows:
```bash
uv run inspect view
```

All results will be saved under `results/`. We cache runs via the combination of: `(run_name, dataset, model, strategy)`

---

## 🤲 Citation

If you find our work useful, please consider citing:

```bibtex
@article{balepur2026check,
  title={Check The Scoreboard: An Analysis of Scoring Schemes on Multiple-Choice Evaluation},
  author={Balepur, Nishant and Xu, Paiheng and Ai, Wei and Choi, Eunsol and Rudinger, Rachel and Boyd-Graber, Jordan},
  journal={arXiv preprint arXiv:2608.29887},
  year={2026}
}
```

## 📧 Contact

For questions, issues, or collaborations, please reach out to [nbalepur@umd.edu](mailto:nbalepur@umd.edu) or [paiheng@umd.edu](mailto:paiheng@umd.edu).
