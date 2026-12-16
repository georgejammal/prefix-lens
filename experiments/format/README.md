# Prompt-boundary sensitivity

[Paired audit](../../results/format-audit-v1/REPORT.md) · [Per-prompt evidence](../../results/format-audit-v1/per_prompt.csv) · [Macro scores](../../results/format-audit-v1/sensitivity.csv) · [Gemma poetry](../../results/gemma-poetry-audit/REPORT.md)

The audit changes just one final ASCII space when present. The prompt is a raw completion in both cases. All three models use the same frozen heads and maps within each paired test. This affects which prompts pass the first-token correctness filter and can separately affect the intermediate readout. We report the archived cohorts, new eligible cohorts and a fixed set of scoreable nondevelopment prompts.

The [collector](measure.py) checks agreement between the upstream grader, native forward pass and the first token of cached generation. The [independent Gemma check](poetry_audit.py) examines whether markup or a token boundary explains missing poetry cases. Whole-word and optional emphasis-tag diagnostics use at most three generated tokens. The [report](report.py) documents the failed two-card attempt and the completed three-card rerun.

From the checkout, follow the [CPU replay instructions](../README.md) and run `python experiments/replay.py format`. This loads the [archived comparisons](compare.py), runs [consistency tests](test_audit.py) and regenerates the tables under `runs/format/outputs/format-audit-v1`. The replay requires both the formatting records and the original eligibility records. It verifies the original all-layer counts of 31, 63 and 59 lists.

For fresh Slurm collection, use the native environment and `format MODEL`. Use a clean output directory to load the published Gemma weights. The separate `poetry gemma` control uses the model checkpoint. The successful Gemma audit used three RTX 3090 GPUs. The three-model chart uses the trimmed condition for every prompt. The formatting comparison is a sensitivity analysis. Selecting a prompt ending after seeing the correct answer would introduce label leakage.
