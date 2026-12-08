"""Read the model's probability for a JSON field's value from Inspect log-probs.

CS 4650 addition (not in the paper's code). For the schemes in
LOGPROB_STRATEGIES, main.py asks Inspect for log-probs (top 20 per token). We
find the token where the model writes a field's value, e.g. the letter in
"answer": "B" or the digit in "confidence": 2, and from the top-20
alternatives at that position compute the probability of each allowed value
(choice letters, or confidence levels 1-3), renormalized over those values.

  - answer_logprobs() runs in the solver (via run_llm_with_prompt) and is saved
    in metadata["answer_logprobs"].
  - confidence_logprobs() runs in scripts/extract_results.py, on the log-probs
    stored in the .eval log, for the confidence scheme.

Providers report tokens in one of two formats, detected from the tokens
themselves so any provider prefix (hf/, vllm/, mlx/, ...) works:
  - byte-level BPE strings ("Ġ" = space, "Ċ" = newline), as Inspect's hf
    provider gives them. hf also records, at each position, the most likely
    token rather than the one generated (Qwen's repetition penalty is applied
    after the logits Inspect reads).
  - plain text, with real UTF-8 bytes (OpenAI-compatible, e.g. vllm), where
    each position records the token actually generated.
Every token is turned back into bytes, and we walk the reply position by
position, taking the first of (recorded token, then its top alternatives) whose
bytes continue the reply.

Qwen's tokenizer writes the answer letter as its own token ("A") after ' "',
ABSTAIN starts with the token "AB" at that position, and the confidence digit is
its own token ("1") after a separate space token. A token that also carries a
prefix (e.g. '"A') is handled by comparing alternatives after the same prefix.

With a response prefill (main.py --prefill, utils/prefill.py), the reply we
parse is the prefill plus the model's continuation, but the provider reports
log-probs only for the continuation, so the walk starts after the prefill.

Nothing here raises: problems are recorded in the result's "note".
"""

import math
import re
import string

# Schemes whose answer letter we read probabilities for.
LOGPROB_STRATEGIES = ("normal", "normal_negative", "confidence")
TOP_LOGPROBS = 20

ANSWER_KEY = re.compile(r'"answer"\s*:\s*"')
CONFIDENCE_KEY = re.compile(r'"confidence"\s*:\s*"?')
CONFIDENCE_LEVELS = ["1", "2", "3"]


def _bytes_to_unicode():
    """GPT-2 byte-level BPE alphabet, which Qwen2 uses: byte -> printable char."""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


BPE_BYTE = {char: byte for byte, char in _bytes_to_unicode().items()}
BPE_SPACE, BPE_NEWLINE = "Ġ", "Ċ"  # "Ġ", "Ċ"


def _is_bpe(content):
    """True if tokens are byte-level BPE strings rather than plain text.

    Replies always contain spaces or newlines: in BPE form they appear as Ġ / Ċ,
    in plain form as real whitespace.
    """
    tokens = [lp.token or "" for lp in content]
    bpe_marks = any(BPE_SPACE in t or BPE_NEWLINE in t for t in tokens)
    plain_marks = any(" " in t or "\n" in t for t in tokens)
    return bpe_marks and not plain_marks


def _token_bytes(tok, bpe):
    """The bytes a Logprob / TopLogprob stands for, or None if unknown."""
    if bpe:
        if tok.token and all(c in BPE_BYTE for c in tok.token):
            return bytes(BPE_BYTE[c] for c in tok.token)
        return None
    if tok.bytes and all(0 <= b < 256 for b in tok.bytes):
        return bytes(tok.bytes)
    return tok.token.encode("utf-8") if tok.token else None


def _show(b, tok):
    return b.decode("utf-8", errors="replace") if b is not None else tok.token


def _content(output):
    choice = output.choices[0] if output is not None and output.choices else None
    return choice.logprobs.content if choice is not None and choice.logprobs else None


def value_probs(content, reply, key, options, field, prefill=""):
    """Probability of each option at the token where `key`'s value starts.

    key: compiled regex ending right where the value starts.
    options: allowed values, each a single character (compared case-insensitively).
    field: the JSON field's name, for notes.
    prefill: text at the start of `reply` that was part of the prompt, not
        generated (no log-probs); the tokens in `content` start after it.
    Returns a dict; "located" says whether the value's token was found.
    """
    res = {"located": False, "note": "", "value_in_reply": None, "token_index": None,
           "token": None, "token_format": None, "probs": {}, "mass": None, "top_logprobs": []}
    if not content:
        res["note"] = "the provider returned no log-probs"
        return res
    match = key.search(reply)
    if not match:
        res["note"] = f'no "{field}" field in the reply'
        return res
    res["value_in_reply"] = reply[match.end():match.end() + 1]
    target = len(reply[:match.end()].encode("utf-8"))  # byte offset of the value
    text = reply.encode("utf-8")
    start_offset = len(prefill.encode("utf-8"))
    if not reply.startswith(prefill):
        res["note"] = "the reply doesn't start with the prefill"
        return res
    if target < start_offset:
        res["note"] = f'the "{field}" value is inside the prefill'
        return res
    bpe = _is_bpe(content)
    res["token_format"] = "byte-level BPE" if bpe else "plain text"

    # Walk positions until we reach the token holding the value.
    offset, pos, prefix = start_offset, None, b""
    for i, lp in enumerate(content):
        start = offset
        for cand in [lp] + list(lp.top_logprobs or []):
            b = _token_bytes(cand, bpe)
            if b and text.startswith(b, offset):
                offset += len(b)
                break
        else:
            res["note"] = f"could not match token {i} to the reply text"
            return res
        if offset > target:
            pos, prefix = i, text[start:target]  # prefix: part of the token before the value
            break
    if pos is None:
        res["note"] = "the reply's tokens ended before the value"
        return res

    # The generated token is normally in the top list; add it if it isn't.
    alts = list(content[pos].top_logprobs or [])
    if all(_token_bytes(a, bpe) != _token_bytes(content[pos], bpe) for a in alts):
        alts = [content[pos]] + alts
    allowed = [o.upper() for o in options]
    raw = {}
    for alt in alts:
        b = _token_bytes(alt, bpe)
        res["top_logprobs"].append({"token": _show(b, alt), "logprob": float(alt.logprob)})
        if b is None or not b.startswith(prefix):
            continue
        rest = b[len(prefix):].decode("utf-8", errors="ignore")
        if rest and rest[0].upper() in allowed and (len(rest) == 1 or not rest[1].isalnum()):
            raw[rest[0].upper()] = raw.get(rest[0].upper(), 0.0) + math.exp(float(alt.logprob))

    res.update(located=True, token_index=pos, token=_show(_token_bytes(content[pos], bpe), content[pos]))
    res["mass"] = sum(raw.values())
    if res["mass"] > 0:
        res["probs"] = {o: raw.get(o, 0.0) / res["mass"] for o in allowed}
    return res


def answer_logprobs(output, reply, parsed_answer, n_choices, model_name=None, prefill=""):
    """Answer-letter probabilities for metadata["answer_logprobs"]. Always returns a dict."""
    chosen = str(parsed_answer or "").strip().upper()
    valid = list(string.ascii_uppercase[:n_choices])
    v = value_probs(_content(output), reply, ANSWER_KEY, valid, "answer", prefill)
    result = {"found": False, "note": v["note"], "chosen": chosen, "token_index": v["token_index"],
              "answer_token": v["token"], "token_format": v["token_format"],
              "letter_probs": v["probs"], "letter_mass": v["mass"], "p_chosen": None,
              "top_logprobs": v["top_logprobs"]}
    if not v["located"]:
        return result
    if chosen == "ABSTAIN":
        result["note"] = "abstained; letter_probs is the letter distribution at the answer position"
    elif chosen not in valid:
        result["note"] = f"parsed answer {chosen!r} is not one of {''.join(valid)}"
    elif v["value_in_reply"].upper() != chosen:
        result["note"] = f"letter at the answer position ({v['value_in_reply']!r}) differs from the parsed answer"
    elif not v["probs"]:
        result["note"] = "no valid letter among the top log-probs at the answer position"
    else:
        result["found"] = True
        result["p_chosen"] = v["probs"][chosen]
    return result


def confidence_logprobs(output, reply, stated_confidence, prefill=""):
    """Probabilities of confidence levels 1-3 at the confidence digit. Always returns a dict."""
    stated = str(stated_confidence).strip()
    v = value_probs(_content(output), reply, CONFIDENCE_KEY, CONFIDENCE_LEVELS, "confidence", prefill)
    result = {"found": False, "note": v["note"], "stated": stated, "token_index": v["token_index"],
              "token": v["token"], "probs": v["probs"], "mass": v["mass"]}
    if not v["located"]:
        return result
    if stated not in CONFIDENCE_LEVELS:
        result["note"] = f"stated confidence {stated!r} is not 1, 2 or 3"
    elif v["value_in_reply"] != stated:
        result["note"] = f"digit at the confidence position ({v['value_in_reply']!r}) differs from the parsed confidence"
    elif not v["probs"]:
        result["note"] = "no confidence level among the top log-probs at that position"
    else:
        result["found"] = True
    return result


def _safe(fn, *args):
    try:
        return fn(*args)
    except Exception as ex:  # never fail a sample (or an extraction) over this analysis
        return {"found": False, "note": f"error reading log-probs: {ex!r}"}


def safe_answer_logprobs(output, reply, parsed_answer, n_choices, model_name=None, prefill=""):
    return _safe(answer_logprobs, output, reply, parsed_answer, n_choices, model_name, prefill)


def safe_confidence_logprobs(output, reply, stated_confidence, prefill=""):
    return _safe(confidence_logprobs, output, reply, stated_confidence, prefill)
