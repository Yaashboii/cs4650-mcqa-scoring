"""Turn Inspect .eval logs into one CSV per run, one row per question.

Writes extracted/<run_name>/<dataset>/<model>/<strategy>.csv with columns:
    sample_id       Inspect's 1-based position of the question in the dataset file
    question_id     the dataset's own "id" field (looked up by position, checked by text)
    n_choices, gold
    json_<key>      every key of the final parsed JSON (lists/dicts as JSON strings)
    raw_text        the model's own text from its final call (metadata["raw_outputs"],
                    or the assistant messages in logs made before our retry fix);
                    with --prefill it starts with the prefill, e.g. {"answer": "
    n_model_calls   model calls for this question (JSON-parse retries count)
    parse_failed    True if every parse attempt failed and the default answer was used
    parse_errors    why each rejected reply was rejected (not JSON, or unusable, e.g.
                    "answer" not a choice letter), separated by " | "
    errored         True if the question raised an error (after Inspect's retries).
                    Its score is left empty, and Inspect leaves it out of the run's
                    metrics, so it never looks like an ordinary 0.
    score           the scheme's score for this question (empty if errored)
    error           Inspect's error message if the question errored, else empty
For normal, normal_negative and confidence (see utils/answer_logprobs.py):
    logprob_found   True if the answer letter's token was located in the reply
    p_A ... p_E     the model's probability for each choice letter at that token,
                    renormalized over the valid letters (empty past the last choice)
    p_chosen        that probability for the letter the model answered
    letter_mass     share of the top-20 probability on valid letters before
                    renormalizing (low = the model was considering other tokens)
    logprob_note    why the letter wasn't located (or "abstained", with p_* still
                    filled in: the letter distribution where it abstained)
For confidence, also, from the digit in "confidence": N:
    conf_logprob_found          True if the digit's token was located
    p_conf_1, p_conf_2, p_conf_3  probability of each level, renormalized over 1-3
    conf_logprob_note           why it wasn't located
For answer_until_correct, each attempt k also gets attempt_k_answer,
attempt_k_raw and attempt_k_parse_failed (columns go up to the largest
number of attempts in the run).

Why raw_text doesn't come from output.completion: every solver sets
state.output.completion to the parsed answer after generating, and the
model-call record in the log points at that same object, so it ends up holding
the parsed letter, not what the model wrote.

Usage:
    python scripts/extract_results.py                  # every log in logs/
    python scripts/extract_results.py --run smoke      # only one run_name
"""

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from inspect_ai.log import read_eval_log  # noqa: E402

from utils.answer_logprobs import CONFIDENCE_LEVELS, safe_confidence_logprobs  # noqa: E402
from utils.checkpoint import extract_dataset_name, sanitize_model_name  # noqa: E402
from utils.prompt_utils import check_reply  # noqa: E402

# run_llm_with_prompt tries this many times before using the default JSON.
MAX_PARSE_ATTEMPTS = 3
TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T[\d-]+?[+-]\d{2}-\d{2}_")


def run_key(log_path, log):
    """(run_name, dataset, model, strategy) for a log, matching main.py's naming."""
    args = log.eval.task_args
    strategy, dataset_path = args["strategy"], args["dataset_path"]
    dataset = extract_dataset_name(dataset_path)
    model = sanitize_model_name(log.eval.model)
    # main.py names the log "<timestamp>_<run_name>_<dataset>_<model>_<strategy>".
    name = TIMESTAMP.sub("", Path(log_path).stem)
    suffix = f"_{dataset}_{model}_{strategy}"
    if not name.endswith(suffix):
        raise ValueError(f"{log_path}: name doesn't end with {suffix!r}, can't find run_name")
    return name[: -len(suffix)], dataset, model, strategy


def load_dataset_rows(dataset_path):
    path = Path(dataset_path)
    if not path.is_absolute():
        path = REPO / path
    if path.suffix.lower() not in (".jsonl", ".json") or not path.exists():
        return None
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def usable(text, strategy, n_choices):
    """Whether run_llm_with_prompt accepts this reply (valid JSON and usable)."""
    return check_reply(text, strategy, n_choices)[1] is None


def group_into_attempts(raw_texts, n_attempts, strategy, n_choices):
    """Split one question's model calls into answer_until_correct attempts.

    Mirrors run_llm_with_prompt: an attempt ends at the first usable reply,
    or after MAX_PARSE_ATTEMPTS replies that aren't.
    """
    attempts, current = [], []
    for text in raw_texts:
        current.append(text)
        if usable(text, strategy, n_choices) or len(current) == MAX_PARSE_ATTEMPTS:
            attempts.append(current)
            current = []
    if current:
        attempts.append(current)
    if len(attempts) != n_attempts:
        print(f"    warning: {len(raw_texts)} model calls split into {len(attempts)} "
              f"attempts, but the solver recorded {n_attempts}", file=sys.stderr)
    return attempts


def confidence_row(sample, meta, parsed, raw_texts):
    """Confidence-digit probabilities from the parsed reply's log-probs."""
    if meta.get("parse_failed"):
        return {"found": False, "note": "no reply parsed as JSON; the default answer was used"}
    calls = [e for e in sample.events
             if type(e).__name__ == "ModelEvent" and e.output is not None and e.output.choices]
    if not calls or not raw_texts:
        return {"found": False, "note": "no model call in the log"}
    if len(calls) != len(raw_texts):
        return {"found": False, "note": f"{len(calls)} model calls but {len(raw_texts)} raw replies; "
                                        "can't tell which call was parsed"}
    # The parsed reply is the last call (run_llm_with_prompt stops at the first that parses).
    return safe_confidence_logprobs(calls[-1].output, raw_texts[-1], parsed.get("confidence"),
                                    meta.get("prefill", ""))


def cell(value):
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def sample_row(sample, strategy, dataset_rows):
    meta = sample.metadata or {}
    parsed = meta.get("parsed_json") or {}
    # Since our fix in utils/prompt_utils.py, every raw reply is in
    # metadata["raw_outputs"]. Older logs kept them all as assistant messages.
    raw_texts = meta.get("raw_outputs") or [m.text for m in sample.messages if m.role == "assistant"]

    question_id = ""
    if dataset_rows is not None and isinstance(sample.id, int) and sample.id <= len(dataset_rows):
        record = dataset_rows[sample.id - 1]
        if record.get("question", "").strip() == str(sample.input).strip():
            question_id = record.get("id", "")
        else:
            print(f"    warning: sample {sample.id} text doesn't match dataset line "
                  f"{sample.id}; leaving question_id empty", file=sys.stderr)

    score = next(iter(sample.scores.values())).value if sample.scores else ""

    row = {
        "sample_id": sample.id,
        "question_id": question_id,
        "n_choices": len(sample.choices or []),
        "gold": sample.target,
    }
    row.update({f"json_{k}": cell(v) for k, v in parsed.items()})
    row.update({
        "raw_text": raw_texts[-1] if raw_texts else "",
        "n_model_calls": len(raw_texts),
        "parse_failed": bool(meta.get("parse_failed", False)),
        "parse_errors": " | ".join(meta.get("parse_errors", [])),
        "errored": sample.error is not None,
        "score": "" if sample.error is not None else score,
        "error": sample.error.message if sample.error else "",
    })

    # Letter probabilities from log-probs (normal, normal_negative, confidence).
    al = meta.get("answer_logprobs")
    if al is not None:
        probs = al.get("letter_probs") or {}
        row["logprob_found"] = bool(al.get("found"))
        for letter in "ABCDE":
            row[f"p_{letter}"] = probs.get(letter, "")
        row["p_chosen"] = al["p_chosen"] if al.get("p_chosen") is not None else ""
        row["letter_mass"] = al["letter_mass"] if al.get("letter_mass") is not None else ""
        row["logprob_note"] = al.get("note", "")

    # Confidence-level probabilities, computed here from the log-probs in the log.
    if strategy == "confidence":
        conf = confidence_row(sample, meta, parsed, raw_texts)
        row["conf_logprob_found"] = bool(conf.get("found"))
        for level in CONFIDENCE_LEVELS:
            row[f"p_conf_{level}"] = (conf.get("probs") or {}).get(level, "")
        row["conf_logprob_note"] = conf.get("note", "")

    if strategy == "answer_until_correct":
        per_attempt_json = meta.get("all_parsed_json", [])
        n_choices = len(sample.choices or [])
        groups = group_into_attempts(raw_texts, len(per_attempt_json), strategy, n_choices)
        for k, (group, pj) in enumerate(zip(groups, per_attempt_json), start=1):
            row[f"attempt_{k}_answer"] = pj.get("answer", "")
            row[f"attempt_{k}_raw"] = group[-1]
            row[f"attempt_{k}_parse_failed"] = not usable(group[-1], strategy, n_choices)
    return row


def write_csv(rows, path):
    # Union of columns, in first-seen order, so every json_* and attempt_* key appears.
    columns = []
    for row in rows:
        columns += [c for c in row if c not in columns]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--logs", type=Path, default=REPO / "logs")
    parser.add_argument("--out", type=Path, default=REPO / "extracted")
    parser.add_argument("--run", help="only extract this run_name")
    args = parser.parse_args()

    # Several logs can share a key (a rerun after a crash). Keep the newest
    # successful one; file names start with a timestamp, so sorting is by time.
    by_key = defaultdict(list)
    for log_path in sorted(args.logs.glob("*.eval")):
        header = read_eval_log(log_path, header_only=True)
        key = run_key(log_path, header)
        if args.run is None or key[0] == args.run:
            by_key[key].append((log_path, header.status))

    if not by_key:
        print(f"No matching .eval logs in {args.logs}")
        return

    for key, logs in sorted(by_key.items()):
        logs = [(p, status) for p, status in logs if status != "started"]  # still running
        if not logs:
            print(f"  skipping {key}: its only log is still running")
            continue
        successful = [p for p, status in logs if status == "success"]
        if not successful:
            print(f"  skipping {key}: no successful log (statuses: "
                  f"{', '.join(status for _, status in logs)})", file=sys.stderr)
            continue
        log_path = successful[-1]
        if len(logs) > 1:
            print(f"  note: {len(logs)} logs for {key}; using newest successful: {log_path.name}")

        log = read_eval_log(log_path, resolve_attachments=True)
        run_name, dataset, model, strategy = key
        dataset_rows = load_dataset_rows(log.eval.task_args["dataset_path"])
        rows = [sample_row(s, strategy, dataset_rows) for s in (log.samples or [])]

        out_path = args.out / run_name / dataset / model / f"{strategy}.csv"
        write_csv(rows, out_path)
        n_failed = sum(r["parse_failed"] for r in rows)
        n_errored = sum(r["errored"] for r in rows)
        print(f"{out_path.relative_to(args.out.parent) if args.out.is_relative_to(REPO) else out_path}: "
              f"{len(rows)} rows, {n_failed} parse failures, {n_errored} errored")


if __name__ == "__main__":
    main()
