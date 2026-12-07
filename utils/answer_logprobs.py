"""Read the model's probability for each answer letter from Inspect log-probs.

CS 4650 addition (not in the paper's code). For the schemes in
LOGPROB_STRATEGIES, main.py asks Inspect for log-probs (top 20 per token), and
run_llm_with_prompt calls answer_logprobs() on the reply that was parsed. We
find the token where the model writes the letter inside "answer": "...", and
from the top-20 alternatives at that position compute the probability of each
valid choice letter, renormalized over those letters.

Providers report tokens differently, so every token is turned back into the
bytes it stands for before matching it against the reply text:
  - hf/: tokens are byte-level BPE strings ("Ġ" = space, "Ċ" = newline), and
    each position records the most likely token, which is not always the one
    generated (Qwen's repetition penalty is applied after the logits Inspect
    reads). Its log-probs are from the raw logits, before top_k or penalties.
  - vllm/ (OpenAI-compatible): tokens are plain text with real UTF-8 bytes, and
    each position records the token actually generated.
So we walk the reply position by position and, at each, take the first of
(recorded token, then its top alternatives) whose bytes continue the reply.

Qwen's tokenizer writes the letter as its own token ("A") after the token ' "'
(or '":"'), and ABSTAIN starts with the token "AB" at the same position. A
token that also carries the prefix (e.g. '"A') is handled by comparing
alternatives after the same prefix.

Nothing here raises: problems are recorded in the result's "note".
"""

import math
import re
import string

# Schemes whose single answer letter we read probabilities for.
LOGPROB_STRATEGIES = ("normal", "normal_negative", "confidence")
TOP_LOGPROBS = 20

ANSWER_KEY = re.compile(r'"answer"\s*:\s*"')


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


def answer_logprobs(output, reply, parsed_answer, n_choices, model_name):
    """Letter probabilities at the answer position. Always returns a dict."""
    result = {"found": False, "note": "", "chosen": None, "token_index": None,
              "answer_token": None, "letter_probs": {}, "letter_mass": None,
              "p_chosen": None, "top_logprobs": []}
    chosen = str(parsed_answer or "").strip().upper()
    result["chosen"] = chosen
    valid = list(string.ascii_uppercase[:n_choices])

    choice = output.choices[0] if output and output.choices else None
    content = choice.logprobs.content if choice and choice.logprobs else None
    if not content:
        result["note"] = "the provider returned no log-probs"
        return result

    match = ANSWER_KEY.search(reply)
    if not match:
        result["note"] = 'no "answer": "..." in the reply'
        return result
    letter_char = reply[match.end():match.end() + 1]
    target = len(reply[:match.end()].encode("utf-8"))  # byte offset of the letter
    text = reply.encode("utf-8")
    bpe = model_name.startswith("hf/")

    # Walk positions until we reach the token holding the letter.
    offset, pos = 0, None
    for i, lp in enumerate(content):
        start = offset
        for cand in [lp] + list(lp.top_logprobs or []):
            b = _token_bytes(cand, bpe)
            if b and text.startswith(b, offset):
                offset += len(b)
                break
        else:
            result["note"] = f"could not match token {i} to the reply text"
            return result
        if offset > target:
            pos = i
            prefix = text[start:target]  # part of the token before the letter
            break
    if pos is None:
        result["note"] = "the reply's tokens ended before the answer letter"
        return result

    # Probability of each valid letter among the top alternatives at that position.
    # The generated token is normally in the top list; add it if it isn't.
    alts = list(content[pos].top_logprobs or [])
    if all(_token_bytes(a, bpe) != _token_bytes(content[pos], bpe) for a in alts):
        alts = [content[pos]] + alts
    raw = {}
    for alt in alts:
        b = _token_bytes(alt, bpe)
        result["top_logprobs"].append({"token": _show(b, alt), "logprob": float(alt.logprob)})
        if b is None or not b.startswith(prefix):
            continue
        rest = b[len(prefix):].decode("utf-8", errors="ignore")
        if rest and rest[0].upper() in valid and (len(rest) == 1 or not rest[1].isalnum()):
            raw[rest[0].upper()] = raw.get(rest[0].upper(), 0.0) + math.exp(float(alt.logprob))

    result["token_index"] = pos
    result["answer_token"] = _show(_token_bytes(content[pos], bpe), content[pos])
    mass = sum(raw.values())
    result["letter_mass"] = mass
    if mass > 0:
        result["letter_probs"] = {L: raw.get(L, 0.0) / mass for L in valid}

    if chosen == "ABSTAIN":
        result["note"] = "abstained; letter_probs is the letter distribution at the answer position"
    elif chosen not in valid:
        result["note"] = f"parsed answer {chosen!r} is not one of {''.join(valid)}"
    elif letter_char.upper() != chosen:
        result["note"] = f"letter at the answer position ({letter_char!r}) differs from the parsed answer"
    elif mass == 0:
        result["note"] = "no valid letter among the top log-probs at the answer position"
    else:
        result["found"] = True
        result["p_chosen"] = result["letter_probs"][chosen]
    return result


def safe_answer_logprobs(output, reply, parsed_answer, n_choices, model_name):
    """answer_logprobs(), but an unexpected error is recorded, not raised."""
    try:
        return answer_logprobs(output, reply, parsed_answer, n_choices, model_name)
    except Exception as ex:  # never fail a sample over this analysis
        return {"found": False, "note": f"error reading log-probs: {ex!r}"}
