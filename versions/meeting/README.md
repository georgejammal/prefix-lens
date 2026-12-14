# meeting

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/Single-score-lens/meeting-pairs-qwen-v1/factorial.csv)

Compare a head, its downstream neuron and the combined signal under the original single-score rule.

## Source map

| File | Purpose or main definitions |
|---|---|
| [meeting_math.py](meeting_math.py) | Score a fractional weakening along each released, pre-final-norm J++ token direction. |
| [meeting_collect.py](meeting_collect.py) | Collect a clean state and its greedy-answer log-probability gradient at each read site. |
| [meeting_olmo.py](meeting_olmo.py) | Apply the fixed fractional-weakening lens to OLMo with its released maps and own graded cohort. |
| [meeting_pair_score.py](meeting_pair_score.py) | Evaluate component-specific concept readouts and the paired factorial interventions. |
| [meeting_pairs.py](meeting_pairs.py) | Profile every same-block head to gated-MLP-neuron connection and intervene on selected pairs. |
| [meeting_score.py](meeting_score.py) | Test the fixed lens on the released held-out cohort, keep seven- and 63-layer comparisons. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [hlens](../h-lens/src/hlens/), [workspace_lens](../../third_party/jpp_lens/src/workspace_lens/), [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
