# rank1-latency

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/rank1-latency/summary.json)

Compare full and early-stopped searches on identical prompts and confirm the identities of the winners.

## Source map

| File | Purpose or main definitions |
|---|---|
| [run.py](run.py) | Paired timing on saved seven-layer activations, one target per search. |
| [summarize.py](summarize.py) | Validate every measured winner, then summarize paired per-query latencies. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.
