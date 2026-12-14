# main_500_final: use this folder for the analysis

All 80 runs (8 models x 2 datasets x 5 schemes, 500 questions each), one CSV per run:
`<dataset>/<model>/<scheme>.csv`.

- `normal`, `normal_negative`, `confidence`, `answer_until_correct`: copied from `main_500`.
- `elimination`: copied from `main_500_elimfix`, the rerun with the fixed prefill.

Don't use `main_500/*/*/elimination.csv`: the old elimination prefill made most
replies unparseable (see GROUP_SETUP.md). The two source folders are kept unchanged.
