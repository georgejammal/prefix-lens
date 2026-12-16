# Prefix Lens measurements

These compressed files hold the per-event measurements behind the [experiments on main](https://github.com/georgejammal/prefix-lens/tree/main/experiments). Use the code on main to download and verify the required shards. The surrounding code on this data branch is the original all-layer release.

- **roles** holds attention masses, country logits, token spans, intervention trials and the two historical controls.
- **implicit** holds native and V100 study outputs for the readout, arithmetic, suppression, swapping and sentence experiments.
- **format** holds the paired prompt-format reruns and the inputs needed for archived correctness comparisons.

Each archive can be read independently. [The manifest](manifest.json) records filenames, sizes and SHA-256 digests. No base model or J++ checkpoints are included.

The original evaluation inputs and map tools are from [J++](https://github.com/safety-research/jpp_lens/tree/d7efc0de372e20589e899188c0cfe8434acc63ec) and [Jacobian Lens](https://github.com/anthropics/jacobian-lens). See the [license](../third_party/jpp_lens/LICENSE) and [notice](../third_party/jpp_lens/NOTICE). The new geographic tasks use normalized [GeoNames](https://www.geonames.org/about.html) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and original templates. The animal vocabulary uses [WordNet 3.0](https://wordnet.princeton.edu/). The [data guide](https://github.com/georgejammal/prefix-lens/blob/main/experiments/implicit/DATA.md) and [WordNet license](https://github.com/georgejammal/prefix-lens/blob/main/experiments/implicit/srcdata/WordNet-LICENSE.txt) accompany the analysis.
