# Report drafts

LaTeX pieces for the final report, to paste or `\input` into Overleaf (ACL template).

- `methods.tex`: Experimental Setup / Methods. Yashas: models, schemes, generation, parsing, log-probs. Cruz: data size (500), the ELIM prefill fix, bfloat16 accuracy, Compute. One `\todo` left for Cruz (ELIM rerun hours) and the repository footnote. Needs `booktabs` and `array` in the preamble.
- `appendix_experiments.tex`: appendix with run times (Table `tab:runtimes`, referenced from Compute) and parse-failure rates per run. Needs `booktabs`.
- `methods_refs.bib`: BibTeX entries cited in `methods.tex`; merge into the main bibliography.
