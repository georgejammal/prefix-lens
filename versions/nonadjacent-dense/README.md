# nonadjacent-dense

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/All-nonadjacent-J++/scores.csv)

Scan fixed layer gaps and then every nonadjacent pair. Keep cutoffs and numbers of points per pair separate.

## Source map

| File | Purpose or main definitions |
|---|---|
| [all_pairs.py](all_pairs.py) | Score J++ on uniform interior grids for non-adjacent layer pairs. |
| [analyze_all_pairs.py](analyze_all_pairs.py) | Summarize all-pairs J++ scores, with paired intervals and new-target layer attribution. |
| [analyze_olmo_density.py](analyze_olmo_density.py) | Compare all-pairs OLMo J++ grids on exactly the same prompts and targets. |
| [analyze_ten_points.py](analyze_ten_points.py) | Compare the all-pairs five- and ten-point J++ grids on paired targets. |
| [dense_nonadjacent.py](dense_nonadjacent.py) | Evaluate uniformly spaced interior points on the original fixed, nonadjacent layer paths. |
| [recall20.py](recall20.py) | Replay the archived non-adjacent grids with ranks retained through 20. |
| [report_all_pairs.py](report_all_pairs.py) | Write the experiment report using the audited per-target outputs. |
| [verify_recall20.py](verify_recall20.py) | Rebuild the recall table from saved per-target ranks and audit old cutoffs. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
