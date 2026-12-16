# Upstream J++ code and data

The model adapter, hooks, lens loader and their transitive imports in `src/`, the five raw readout tasks, arithmetic items, and the published Qwen correctness CSV are unmodified files from [safety-research/jpp_lens at d7efc0d](https://github.com/safety-research/jpp_lens/tree/d7efc0de372e20589e899188c0cfe8434acc63ec). See [LICENSE](LICENSE) and [NOTICE](NOTICE), including attribution for the original Anthropic data. The derived evaluation manifests and vocabulary masks in the top-level benchmark directory fix the exact inputs used in our runs.

The frozen maps are downloaded on demand from [the Qwen release](https://huggingface.co/koayon/jpp-lenses/tree/237dab6ea0e611d964bf407f13ba1655f1a6ae43/qwen3.6-27b) and [the OLMo release](https://huggingface.co/danorel/Olmo-3-7B-Instruct-jpp-lens/tree/fd8f1d4e89e32081c722442d784bda70bf15170e). Each model and lens revision is pinned in the [model loader](../../prefix_lens.py).

The additional Slurm studies use the same revision’s token utilities, readout item loaders, scoring helpers, intervention utilities and tiny OLMo, Qwen and Gemma test fixtures. These files remain under this directory. Our experiment code lives in [experiments](../../experiments/).
