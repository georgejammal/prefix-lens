# Implicit concepts, sentences and interventions

[Full report](../../results/implicit-report/REPORT.md) · [Data and attribution](DATA.md) · [Job history](../../results/implicit-report/allocations.csv)

This study keeps the fixed Prefix Lens reader and all-layer J++ comparison. The calibrated sentence and role decoders add supervision. Their accuracy is separate from target recovery in a top-ten list.

| Question | Where to start | Results |
| --- | --- | --- |
| Can a target be read from the prefix? | [Collector](engine.py), [evaluation](suite.py), [expansion](expansion.py) | [Readout scores](../../results/implicit-report/readouts.csv), [depth controls](../../results/implicit-report/matched_depth.csv) |
| Can we identify two participants and the action? | [Country sentences](delegations.py), [noun decoder](open_words.py), [voice](voice.py) | [Countries](../../results/implicit-report/countries.csv), [animals](../../results/implicit-report/animals.csv), [voice](../../results/implicit-report/voice.csv) |
| Does an edit change what the model answers? | [Intermediate swaps](swaps.py), [attention donors](donor.py), [paired role edits](flip.py) | [Swaps by strength](../../results/implicit-report/swaps.csv), [cross-task donors](../../results/implicit-report/cross_donor.csv), [event edits](../../results/implicit-report/event_edits.csv) |
| Does the correct intermediate beat the foil? | [Arithmetic controls](contrast_report.py) | [Arithmetic scores](../../results/implicit-report/arithmetic.csv) |
| Does an instruction change how a named topic appears during copying? | [Suppression](suppress.py) | [Per-condition results](../../results/implicit-report/suppression.csv), [matched depth](../../results/implicit-report/same_depth.csv) |

## Offline analysis

Follow the [environment setup](../README.md) and run `python experiments/replay.py implicit` from the checkout. [The analysis driver](rebuild.py) regenerates summaries and trial-level tables. [Verification](verify.py) checks split overlap, projection counts, intervention controls and complete cohorts. The large per-trial tables and offline example viewer are generated under `runs/implicit/outputs/implicit-report`. The historical job ledger is kept separately. V100 and native results occupy distinct folders. Use the backend specified for each table in the report.

## Fresh measurements

After the [Slurm setup](../README.md), use the stage and model arguments below with your scheduler's allocation flags. Each example is an independent submission. Use hardware and a runtime matching the desired comparison. The GPU stages operate on the staged copy under `runs/gpu/work`.

```sh
sbatch experiments/slurm.sbatch native olmo official test contrast same_test extra swap_original swap_more suppression sentence
sbatch experiments/slurm.sbatch volta qwen official test contrast same_test extra swap_original swap_more suppression sentence
```

The sentence stage continues through the noun, donor, pair and delegation tasks to reuse the loaded model. To reproduce the complete study, repeat the appropriate stages for each model and backend. Run `voice MODEL` and `flip MODEL` on V100 as separate stages after fitting. The voice and event reversal analyses use V100 outputs for all three models.

The main benchmark runs with the [included Gemma checkpoint](../../weights/gemma.safetensors) and `python evaluate.py gemma`. The auxiliary collection below additionally creates the splits used for the intervention studies.

The [Gemma calibration script](calibrate.py) builds its own correctness split, selects heads, and fits the shared interaction on calibration data. The single eligible development poem participates in head ordering only. On native hardware, use `calibrate gemma` first and then `native gemma swap_original swap_more suppression`. The `volta gemma` stage fits a fresh reader if the output directory lacks one. For example, `volta gemma official test` creates the fit required by the attention experiment. The two fits can differ in eligibility and borderline ranks. The archived CPU replay preserves both sets of measurements without needing to fit anything.

The original experiment included retries and both native and emulated BF16. The [hardware coverage table](../../results/implicit-report/hardware_coverage.csv) records which comparisons are available. The study makes no assumption that a recovered word is used causally or that a decoder's output is a verbatim thought.
