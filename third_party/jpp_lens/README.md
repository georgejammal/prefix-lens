# Upstream J++ code and data

The model adapter, hooks, lens loader and their transitive imports in `src/`, the five raw readout task files, and the published Qwen correctness CSV are unmodified files from [safety-research/jpp_lens at d7efc0d](https://github.com/safety-research/jpp_lens/tree/d7efc0de372e20589e899188c0cfe8434acc63ec). See [LICENSE](LICENSE) and [NOTICE](NOTICE), including attribution for the original Anthropic data. The derived evaluation manifests and vocabulary masks in the top-level benchmark directory fix the exact inputs used in our runs.

The frozen maps are downloaded on demand from [the Qwen release](https://huggingface.co/koayon/jpp-lenses/tree/237dab6ea0e611d964bf407f13ba1655f1a6ae43/qwen3.6-27b) and [the OLMo release](https://huggingface.co/danorel/Olmo-3-7B-Instruct-jpp-lens/tree/fd8f1d4e89e32081c722442d784bda70bf15170e). Each model and lens revision is pinned in the evaluator.

## Archive dependencies

The historical implementations also use the pinned upstream fitting, routing, evaluation and intervention modules and the original [CLI](scripts/jpp_cli.py). The [order-of-operations data](data/jlens/evaluations/lens-eval-order-ops.json) and [probe-swap data](data/jlens/experiments/probe-swap.json) are kept here once. The [directed-modulation file](data/experiment-snapshots/directed-modulation.json) is the saved input used for suppression. The historical scripts share these files. Our own readers, sampling plans and evaluation variants are in [versions](../../versions/).

This is a source subset. The upstream repository contains its complete environment, tests, documentation and release history.
