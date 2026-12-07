"""Check the stored answer-letter probabilities against a direct transformers pass.

Run this on a new machine or provider (especially vllm) before the full grid.
It takes a few questions from a run's .eval log, feeds the same prompt plus the
model's reply up to the answer letter through transformers, and compares the
letter probabilities with the ones saved in metadata["answer_logprobs"].

    python scripts/check_logprobs.py --run smoke --strategy normal --n 3

The check runs in float32, the model's exact distribution. The experiment
itself runs in bfloat16 (Inspect's hf provider and vLLM both load Qwen in its
native bfloat16), which keeps about 3 significant digits. So differences up to
about 0.03 are expected when the model isn't near-certain (we measured 0.023 on
a confidence-scheme question with p = 0.85), and near 0 when it is. A
difference well above that means the letter was read at the wrong position or
from the wrong distribution.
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

TOLERANCE = 0.05


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", required=True, help="run_name, e.g. smoke or main")
    parser.add_argument("--strategy", default="normal", choices=["normal", "normal_negative", "confidence"])
    parser.add_argument("--model", help="model name in the log file name (default: newest matching log)")
    parser.add_argument("--n", type=int, default=3, help="questions to check")
    args = parser.parse_args()

    pattern = f"logs/*_{args.run}_*{(args.model or '').replace('/', '_')}*_{args.strategy}.eval"
    logs = sorted(glob.glob(str(REPO / pattern)))
    if not logs:
        sys.exit(f"No log matches {pattern}")
    log = read_eval_log(logs[-1], resolve_attachments=True)
    hf_name = log.eval.model.split("/", 1)[1]  # strip the provider prefix
    print(f"log: {Path(logs[-1]).name}\nmodel: {hf_name}")

    tok = AutoTokenizer.from_pretrained(hf_name)
    model = AutoModelForCausalLM.from_pretrained(hf_name, dtype=torch.float32)
    model.eval()

    worst, checked = 0.0, 0
    for s in log.samples[: args.n]:
        al = (s.metadata or {}).get("answer_logprobs") or {}
        if not al.get("letter_probs"):
            print(f"q{s.id}: no letter probabilities stored ({al.get('note', 'no answer_logprobs')}); skipped")
            continue
        reply = s.metadata["raw_outputs"][-1]
        user_prompt = next(m.text for m in s.messages if m.role == "user")
        prompt = tok.apply_chat_template([{"role": "user", "content": user_prompt}],
                                         add_generation_prompt=True, tokenize=False)
        prefix = reply[: re.search(r'"answer"\s*:\s*"', reply).end()]
        with torch.no_grad():
            logits = model(**tok(prompt + prefix, return_tensors="pt")).logits[0, -1]
        probs = torch.softmax(logits.float(), -1)
        letters = list(al["letter_probs"])
        raw = {L: probs[tok.convert_tokens_to_ids(L)].item() for L in letters}
        total = sum(raw.values())
        diff = max(abs(raw[L] / total - al["letter_probs"][L]) for L in letters)
        worst, checked = max(worst, diff), checked + 1
        print(f"q{s.id}: stored  " + " ".join(f"{L}={al['letter_probs'][L]:.4f}" for L in letters))
        print(f"{'':>{len(str(s.id)) + 2}} direct  " + " ".join(f"{L}={raw[L] / total:.4f}" for L in letters)
              + f"   max diff {diff:.4f}")

    if not checked:
        sys.exit("Nothing to check.")
    verdict = "PASS" if worst < TOLERANCE else "FAIL"
    print(f"\n{verdict}: largest difference {worst:.4f} over {checked} questions (tolerance {TOLERANCE})")
    sys.exit(0 if verdict == "PASS" else 1)


if __name__ == "__main__":
    main()
