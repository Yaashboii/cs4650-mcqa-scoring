# Team notes

## Cruz: MLX backend and pilot

Pull main at commit 36416fd or later.

Your MLX provider needs to (details in GROUP_SETUP.md section 7):

1. continue a prefilled assistant message (`apply_chat_template(..., continue_final_message=True)`);
2. return only the new text and its log-probs;
3. honour the stop strings and keep them in the returned text;
4. stop at the `<|im_end|>` and `<|endoftext|>` token ids.

Use full-precision (bf16) weights, not 4-bit: 4-bit changes the probabilities and will fail the check.

Order:

1. Build the MLX provider, then run the section 7 checks. Both must print PASS.
2. Pilot: Qwen2.5-1.5B and Qwen2.5-1.5B-Instruct, both datasets, all 5 schemes, `--limit 50`, run name `pilot` (see `python scripts/run_grid.py --help`).
3. Run `scripts/extract_results.py` and send the group the CSVs, how long each run took, and your Mac's chip and memory.

You also own the "Compute" paragraph in Methods (`report/methods.tex`): hardware, backend, which models ran where, and total run time.

## Blake: before the analysis

Use the CSVs from `scripts/extract_results.py` (`extracted/<run>/<dataset>/<model>/<scheme>.csv`), not Inspect's run summaries.

1. **Parse failures hit schemes unevenly.** A failed reply gets the paper's default: under negative marking that's ABSTAIN (0), which beats a wrong answer (-1/3); under confidence it's the worst score. Report the parse-failure rate for every model x scheme, and every score both with and without failed parses.
2. **Errored questions** (`errored=True`, blank score) are left out of Inspect's means. Count them separately; don't treat them as 0.
3. **Confidence scores are rescaled** to [0,1] with (marks+6)/9, so even a wrong answer at confidence 1 shows as 0.667. Label the scale, or report raw marks.
4. **Position bias:** report the share of "A" answers per model. The 0.5B models answer "A" almost every time.
5. **Stated vs. actual confidence:** `p_chosen` and `p_A`..`p_E` are the model's answer-letter probabilities; `p_conf_1`..`p_conf_3` are its probabilities for saying confidence 1/2/3. Both are accurate to about +/-0.03.
6. **answer_until_correct logs** show the "already tried" feedback on every call, even call 1. That's a logging quirk: use the `attempt_k` columns in the CSV instead.
