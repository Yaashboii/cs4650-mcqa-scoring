"""Check a run's stored answer probabilities against a direct transformers pass.

Run this on every new backend (vllm, mlx, a new machine) before any grid run:
see "Verifying a new backend" in GROUP_SETUP.md. It takes a few questions from
a run's .eval log, feeds the same prompt plus the model's reply up to the value
through transformers (with --prefill, the reply starts with the prefill, which
the model also saw as the start of its turn), and compares:
  - the answer-letter probabilities saved in metadata["answer_logprobs"], and
  - for the confidence scheme, the confidence-level (1/2/3) probabilities that
    extract_results.py computes from the log.

    python scripts/check_logprobs.py --run backendtest --strategy normal
    python scripts/check_logprobs.py --run backendtest --strategy confidence
    # a backend whose model name transformers can't load (e.g. an MLX repo):
    python scripts/check_logprobs.py --run backendtest --reference Qwen/Qwen2.5-0.5B-Instruct

Works for any provider prefix (hf/, vllm/, mlx/, ...): the reference model is
the name after the prefix unless --reference is given.

The check runs in float32, the model's exact distribution. Backends usually
run in bfloat16 (Inspect's hf provider and vLLM load Qwen in its native
bfloat16), which keeps about 3 significant digits, so differences up to about
0.03 are expected when the model isn't near-certain (we measured 0.023 with
p = 0.85), and near 0 when it is. A quantized model (e.g. MLX 4-bit) really has
different probabilities, so expect larger differences; to test the code path
itself, check that backend with a full-precision model first. A difference far
above these means the value was read at the wrong position or from the wrong
distribution.

Assumes the value is its own token after the prefix, as with Qwen's tokenizer
(the letter "A" after ' "', the digit "1" after ' ').
"""

import argparse
import glob
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import torch  # noqa: E402
from inspect_ai.log import read_eval_log  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from utils.answer_logprobs import (  # noqa: E402
    ANSWER_KEY, CONFIDENCE_KEY, CONFIDENCE_LEVELS, safe_confidence_logprobs,
)


def direct_probs(model, tok, prompt, reply, key, options):
    """Probabilities of `options` as the next token after the reply's `key`."""
    match = key.search(reply)
    if not match:
        return None
    enc = tok(prompt + reply[: match.end()], return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits[0, -1].float(), -1)
    raw = {o: probs[tok.convert_tokens_to_ids(o)].item() for o in options}
    total = sum(raw.values())
    return {o: v / total for o, v in raw.items()} if total > 0 else None


def compare(label, stored, direct):
    keys = list(stored)
    diff = max(abs(stored[k] - direct[k]) for k in keys)
    print(f"  {label:<10} stored " + " ".join(f"{k}={stored[k]:.4f}" for k in keys))
    print(f"  {'':<10} direct " + " ".join(f"{k}={direct[k]:.4f}" for k in keys) + f"   max diff {diff:.4f}")
    return diff


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="\n".join(__doc__.split("\n")[2:]))
    parser.add_argument("--run", required=True, help="run_name, e.g. smoke or backendtest")
    parser.add_argument("--strategy", default="normal", choices=["normal", "normal_negative", "confidence"])
    parser.add_argument("--model", help="part of the model name in the log file name (default: newest log)")
    parser.add_argument("--reference", help="Hugging Face model to compare against "
                                            "(default: the run's model name without its provider prefix)")
    parser.add_argument("--n", type=int, default=3, help="questions to check")
    parser.add_argument("--tolerance", type=float, default=0.05)
    args = parser.parse_args()

    pattern = f"logs/*_{args.run}_*{(args.model or '').replace('/', '_')}*_{args.strategy}.eval"
    logs = sorted(glob.glob(str(REPO / pattern)))
    if not logs:
        sys.exit(f"No log matches {pattern}")
    log = read_eval_log(logs[-1], resolve_attachments=True)
    provider, _, model_name = log.eval.model.partition("/")
    reference = args.reference or model_name
    print(f"log: {Path(logs[-1]).name}\nprovider: {provider}   reference model: {reference}")

    try:
        tok = AutoTokenizer.from_pretrained(reference)
        model = AutoModelForCausalLM.from_pretrained(reference, dtype=torch.float32)
    except Exception as ex:
        sys.exit(f"Could not load {reference!r} with transformers ({ex.__class__.__name__}). "
                 "If the backend uses its own model repo (e.g. an MLX conversion), pass "
                 "--reference with the original model, e.g. Qwen/Qwen2.5-0.5B-Instruct.")
    model.eval()

    diffs, problems = [], []
    for s in log.samples[: args.n]:
        meta = s.metadata or {}
        if meta.get("parse_failed") or not meta.get("raw_outputs"):
            print(f"q{s.id}: no parsed reply; skipped")
            continue
        reply = meta["raw_outputs"][-1]
        user_prompt = next(m.text for m in s.messages if m.role == "user")
        prompt = tok.apply_chat_template([{"role": "user", "content": user_prompt}],
                                         add_generation_prompt=True, tokenize=False)
        print(f"q{s.id}:")

        al = meta.get("answer_logprobs") or {}
        if al.get("letter_probs"):
            direct = direct_probs(model, tok, prompt, reply, ANSWER_KEY, list(al["letter_probs"]))
            diffs.append(compare("answer", al["letter_probs"], direct))
        else:
            problems.append(f"q{s.id} answer: {al.get('note') or 'no answer_logprobs in metadata'}")
            print(f"  answer     not stored: {problems[-1]}")

        if args.strategy == "confidence":
            calls = [e for e in s.events if type(e).__name__ == "ModelEvent" and e.output is not None and e.output.choices]
            parsed = meta.get("parsed_json") or {}
            conf = (safe_confidence_logprobs(calls[-1].output, reply, parsed.get("confidence"),
                                             meta.get("prefill", "")) if calls else {})
            if conf.get("probs"):
                direct = direct_probs(model, tok, prompt, reply, CONFIDENCE_KEY, CONFIDENCE_LEVELS)
                diffs.append(compare("confidence", conf["probs"], direct))
            else:
                problems.append(f"q{s.id} confidence: {conf.get('note') or 'no log-probs'}")
                print(f"  confidence not found: {problems[-1]}")

    if not diffs:
        sys.exit("FAIL: nothing could be compared. " + "; ".join(problems))
    worst = max(diffs)
    ok = worst < args.tolerance and not problems
    print(f"\n{'PASS' if ok else 'FAIL'}: largest difference {worst:.4f} over {len(diffs)} comparisons "
          f"(tolerance {args.tolerance})" + (f"; {len(problems)} values not found" if problems else ""))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
