# Saved experiment results

[Study summary](../../README.md) · [Directory of implementations and evidence](../../versions/) · [Paper comparison](../recall.csv) · [Most recent reader study](tri-lens-v1/RESULTS.md)

These are compact records of earlier evaluations. The naming follows the experiment directories. A folder can contain several checkpoints, cutoffs or scoring protocols. Use the method, split, model, budget and task columns together. Scores in a file need not use the same units as scores in another file.

## Start with the question

| Question | Evidence |
|---|---|
| Which prompts and masks define the paper comparison? | [Benchmark](../../benchmark/), [baseline audit](vanilla-audit/) and [full baseline sweep](figure1-all-v1/) |
| What happened at 100, 200, 300, 500 and 1,000 pairs? | [Paper ranks](../ranks.csv) and [seven-layer plan](prefix-seven-v1/) |
| Does the effect survive a depth limit? | [Depth and budget](depth-review/), [geometry](kv-geometry-v1/) and [same pairs with an MLP](kv-block-v1/) |
| Do second derivatives help? | [Pilots](results/), [Qwen](Hessian-all-layers/), [OLMo](OLMo-depth-and-Hessian/) and [leave-one-out](Per-layer-Hessian/leave-one-out/) |
| What if we interpolate current states? | [Depth paths](J++-depth-interpolation/) and [all nonadjacent pairs](All-nonadjacent-J++/) |
| Where did the large search numbers come from? | [Qwen](Qwen-multiway-readout/), [OLMo](OLMo-multiway-readout/), [Logit Lens](Logit-multiway-readout/) and [visible token control](Visible-target-audit/) |
| How much does supplying the target change the task? | [Guided seven](guided-seven/), [ablations](Targeted-readout-search/), [rank-one stopping](rank1-latency/) and [decoys](decoy-frozen/) |
| How were target-blind lists chosen? | [Initial policies](blind-prefix-v1/), [pooling](staged-attention-v1/), [learned routing](route-search-v2/), [projection limits](qwen-prefix100-v1/) and [oracle](qwen-prefix-oracle-v1/) |
| Which components matter? | [OLMo routes](context-components-v1/), [head order](concept-routing-v1/fixed-mix-heads.csv), [MLP replay](concept-routing-v1/mlp-ablation.csv), [single list](general-pool-v1/) and [layer pools](layer-pool-v1/) |
| Was there a separate arithmetic fit? | [Original fit](arith-route-v1/), [saved per-prompt ranks](arith-route-v1/per-prompt.csv), [top-ten recount](arith-route-v1/wins-at-10.csv) and [later comparison](tri-lens-v1/RESULTS.md) |
| How do the 64-head readers compare? | [OLMo](tri-lens-v1/olmo/), [Qwen](tri-lens-v1/qwen/) and [reader implementation](../../versions/tri-lens-v1/) |
| Which interventions were effective? | [Eligibility and earlier grids](swap-review/), [producer inputs](kv-producer-v1/), [site limits](kv-top-sites-v1/), [higher strengths](kv-strength-v1/), [paper sweep](../swaps.csv) |
| What about suppression, latency and longer contexts? | [Historical live KV](live-kv-v1/), [matched timings](../latency.csv) and [NoLiMa](nolima-v1/) |

## Reading the tables

- **Paper ranks.** One row per model, layer pool, prompt index and intermediate. Each `rank_B` is the lowest rank among accepted IDs over the first `B` draws. A smaller number is better. Each `macro` value averages targets within prompt, prompts within task and tasks equally.
- **Head readers.** In `target_ranks.csv`, column suffixes denote the number of projections. `base` is the frozen head mix. `context` uses token-conditional means. `binding_skip` is Residual Binding. `general.csv` contains the task scores and paired differences. `absent` excludes accepted IDs that occur in the visible prefix. `unseen` additionally excludes calibration labels and foils.
- **Arithmetic.** `hit` requires an accepted intermediate at rank ten or better. `win10` also requires its rank to be no worse than the competing number's. `strict_win10` requires a strictly better rank. `tie10` counts the difference. `switched_in10` requires a win on both members of a pair. Tables that compare competitors use only rows with both valid ranks.
- **Older arithmetic.** [wins-at-10.csv](arith-route-v1/wins-at-10.csv) is a recount of `split=official` rows grouped by method and list count in [per-prompt.csv](arith-route-v1/per-prompt.csv). It preserves the historical ranks while applying the later win definition. [summary.csv](arith-route-v1/summary.csv) retains the earlier metric.
- **Interventions.** Count successful prompts, with eligibility calculated on the clean model. Top-one and top-five denominators can differ. A site is a layer and a position. A site's use in several successful readouts does not make it several edits.
- **Timing.** Milliseconds per cached step, milliseconds per target search over precomputed states and prefill time describe different operations. The [paper latency table](../latency.csv) contains paired per-step measurements.

## Verification and limits

From the repository root, `python results/check_archive.py` checks the saved KV scores, the latest readers and controls, and the earlier arithmetic recount using the standard library. The checker only reads CSV files. Separate legacy analyses can require original caches, input manifests or model weights.

The archive preserves compact summaries and selected per-target records. Large intermediate matrices, binary fitted weights, activation caches, raw scheduler logs and repeated worker shards are excluded. The large Qwen allocation table retains its macro rows. Timing metadata omits worker identities. A missing cell means an unavailable comparison. Zero is an observed result. Historical ranks and the paper's own CSVs remain separate when later replays differ.
