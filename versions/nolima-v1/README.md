# nolima-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/nolima-v1/results.csv)

Explore long-context retrieval with NoLiMa. The sample, target words and metric differ from the five-task benchmark.

## Source map

| File | Purpose or main definitions |
|---|---|
| [beam.py](beam.py) | Replay the archived target-guided seven-layer beam on the same captured prefixes. |
| [audit.py](audit.py) | Rebuild every score from stored ranks. Count hits at the actual fact/question. |
| [budgets.py](budgets.py) | Nested draws. The initial 10k are exactly the established sampling bank. |
| [diagnose.py](diagnose.py) | Post-hoc checks with stored ranks only. No new readouts or fitting. |
| [finish.py](finish.py) | Generate a compact paired report once every method has all 100 trials. |
| [frequency.py](frequency.py) | Exploratory label-matched frequency check using the archived rank arrays. |
| [longrun.py](longrun.py) | Extend the frozen first 3,000 pairs without rescoring any of those lists. |
| [pilot.py](pilot.py) | One prefill and cached step per prompt. No label is used to choose readouts. |
| [prepare.py](prepare.py) | NoLiMa pilot. Freeze the text before inference. Keep labels out of the prompts. |
| [report.py](report.py) | Read only saved output. Pair trials before comparing methods. |
| [three.py](three.py) | Keep the live experiment code and change only the Qwen device map for 24 GiB cards. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [hlens](../h-lens/src/hlens/), [lens_evals](../../third_party/jpp_lens/src/lens_evals/).

## External pilot inputs

[prepare.py](prepare.py) uses the original [NoLiMa book-placement module](https://github.com/adobe-research/NoLiMa/blob/cb14780b249fecf2851127b2101a062c1b2c6430/data/book_haystack.py) as `raw/book_haystack.py` and the [pinned dataset](https://huggingface.co/datasets/amodaresi/NoLiMa/tree/378115b1f136b6ba78f90f78682bc55f70ec3ddd). The external books, placement module and tokenizer snapshots are excluded. The pilot uses 100 fixed two-hop prompts drawn with seed 20261213. It evaluates retrieval of an intermediate, a different endpoint from the original character-name task.
