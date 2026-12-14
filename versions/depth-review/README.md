# depth-review

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/depth-review/expected-recall.csv)

Analyze depth restrictions and the probability of hitting a concept at a fixed sample budget.

## Source map

| File | Purpose or main definitions |
|---|---|
| [expectation.py](expectation.py) | Average the exact expected hit probability over five fixed 1,000-pair samples. |
| [replay.py](replay.py) | Replay saved native pair ranks only. Take the first D eligible triples from the original random order at depth D. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.
