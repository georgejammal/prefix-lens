# blind-prefix-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/blind-prefix-v1/paired-macro.csv)

Select candidate readouts without intermediate labels at inference. Compare orders and budget truncation under a shared grader.

## Source map

| File | Purpose or main definitions |
|---|---|
| [methods.py](methods.py) | Target-blind readouts. No evaluation labels or target names enter this module. |
| [benchmark/olmo.json](benchmark/olmo.json) | Saved configuration or benchmark inputs |
| [benchmark/qwen.json](benchmark/qwen.json) | Saved configuration or benchmark inputs |
| [benchmark/vocabulary-mask.json](benchmark/vocabulary-mask.json) | Saved configuration or benchmark inputs |
| [capture_fit.py](capture_fit.py) | Collect seven prefix layers for the original fit split and verify archived overlaps. |
| [paired.py](paired.py) | Summarize completed methods with paired, prompt-level stratified bootstrap intervals. |
| [report.py](report.py) | Score frozen list outputs. Labels are read here, after inference. |
| [sweep.py](sweep.py) | One GPU worker per model/method. Save once, then score all nested budgets offline. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
