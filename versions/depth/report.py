"""Write a compact held-out report from the verified scores."""

from pathlib import Path
import pandas as pd

DIR = Path("outputs/J++-depth-interpolation")
scores = pd.read_csv(DIR / "scores.csv", keep_default_na=False)
scores["new_pairs"] = pd.to_numeric(scores["new_pairs"], errors="coerce")
checks = pd.read_csv(DIR / "endpoint-check.csv")
target = pd.read_csv(DIR / "target-ranks.csv.gz", keep_default_na=False)
macro = scores.query('task=="macro"').set_index(["lens", "scheme", "reference"])


def row(method, scheme, reference=""):
    return macro.loc[(method, scheme, reference)]


def delta(v):
    return f"{v.estimate_pp:+.2f} [{v.lower_pp:+.2f}, {v.upper_pp:+.2f}]"


lines = [
    "# Interpolating J++ readouts across depth",
    "",
    "Qwen3.6-27B · 329 held-out items · five tasks · 526 item–intermediate pairs",
    "",
    "## Macro recall@10",
    "",
    "The score for each item is the fraction of its labeled intermediates that appear in the top 10 at any tested position. Items are averaged within each task and the five task scores receive equal weight.",
    "",
    "| Readout positions | Count | J++ | Logit Lens | Tuned Lens |",
    "|---|---:|---:|---:|---:|",
]
schemes = {
    "seven": "Paper’s seven real layers",
    "all": "All intermediate layers",
    "adjacent-1": "All layers + one midpoint per adjacent pair",
    "adjacent-2": "All layers + two points per adjacent pair",
    "adjacent-5": "All layers + five points per adjacent pair",
    "shuffled-1": "All layers + one midpoint per nonadjacent pair",
    "shuffled-2": "All layers + two points per nonadjacent pair",
    "shuffled-5": "All layers + five points per nonadjacent pair",
}
lines[4:4] = [
    f"Reading every real intermediate layer raised J++ by {row('J++', 'all', 'seven').estimate_pp:.2f} percentage points and recovered {int(row('J++', 'all', 'seven').new_pairs)} more labeled targets than the seven-layer evaluation. Adding five points per adjacent pair recovered {int(row('J++', 'adjacent-5', 'all').new_pairs)} further targets. The matched nonadjacent control recovered {int(row('J++', 'shuffled-5', 'all').new_pairs)} further targets relative to the same all-layer baseline.",
    "",
]
for scheme, label in schemes.items():
    lines.append(
        f"| {label} | {row('J++', scheme).positions} | "
        + " | ".join(
            f"{row(m, scheme).estimate_pp:.2f}%" for m in ["J++", "Logit", "Tuned"]
        )
        + " |"
    )
lines += [
    "",
    "## Paired changes",
    "",
    "Differences are percentage points with pointwise 95% percentile intervals from 20,000 paired bootstrap draws, resampling items within each task. The grid comparison with all real layers is nested. Adding positions can only increase or preserve a target’s hit indicator. The equal-count nonadjacent control tests the value of choosing neighboring layers.",
    "",
    "| Comparison | J++ | Logit Lens | Tuned Lens |",
    "|---|---:|---:|---:|",
]
for label, scheme, ref in [
    ("All real layers vs. seven", "all", "seven"),
    ("Five adjacent points vs. all real layers", "adjacent-5", "all"),
    ("Five adjacent points vs. five nonadjacent points", "adjacent-5", "shuffled-5"),
]:
    lines.append(
        "| "
        + label
        + " | "
        + " | ".join(delta(row(m, scheme, ref)) for m in ["J++", "Logit", "Tuned"])
        + " |"
    )
lines += [
    "",
    "## Task breakdown for J++",
    "",
    "| Task | Seven real | All real | All real + five adjacent points | Newly recovered pairs beyond all real |",
    "|---|---:|---:|---:|---:|",
]
for t in ["multihop", "multilingual", "typo", "association", "poetry"]:
    s = scores[(scores.lens == "J++") & (scores.task == t)].set_index(
        ["scheme", "reference"]
    )
    lines.append(
        f"| {t.capitalize()} | "
        + " | ".join(
            f"{s.loc[(sch, ''), 'estimate_pp']:.2f}%"
            for sch in ["seven", "all", "adjacent-5"]
        )
        + f" | {int(s.loc[('adjacent-5', 'all'), 'new_pairs'])} |"
    )
keys = ["eval", "item", "intermediate"]
j = target[target.lens == "J++"]
base = j[j.scheme == "all"].set_index(keys)
new = j[j.scheme == "adjacent-5"].set_index(keys)
recovered = new[new.hit & ~base.hit].reset_index()
lines += [
    "",
    "## Concepts recovered by interpolation",
    "",
    f"Five interior points recovered {len(recovered)} additional item–intermediate pairs across {len(recovered[['eval', 'item']].drop_duplicates())} items. The table gives the best rank at any interpolated point for each newly recovered pair. The fraction measures distance from the lower-numbered layer toward the next one.",
    "",
    "| Task | Item | Intermediate | Layers | Fraction | Best rank |",
    "|---|---|---|---:|---:|---:|",
]
for r in recovered.itertuples():
    lines.append(
        f"| {r.eval} | {r.item} | {r.intermediate} | {r.layer_from}–{r.layer_to} | {r.sixths}/6 | {r.best_rank_capped_11} |"
    )
lines += [
    "",
    "## Methods and checks",
    "",
    "For J++, each layer’s own released matrix transports its residual into the final-layer space. Vectors from a pair of layers are linearly interpolated there, then decoded with the model’s frozen final RMSNorm and output head. Logit Lens uses the same procedure with the original residuals. Tuned Lens applies its layer-specific affine translator first. Each model input and readout token position is identical across methods. For poetry, the readout position is the last newline.",
    "",
    "The 63 real readouts use source blocks 0–62 of Qwen3.6-27B. Block 63 is the target of the released maps. The seven paper positions are 8, 16, 24, 32, 40, 48, and 56. The one-, two-, and five-point grids use respectively 1/2, the two thirds, and all five interior sixths. Every grid includes all real sources. The control uses one seeded permutation path with the same endpoints and per-layer participation counts, with every connected pair at least two layers apart. Inference about adjacency is conditional on that control path.",
    "",
    "The public correctness labels, seed-0 split, candidate variants, released semantic filter of 6,116 tokens, and strictly-greater tie rule are shared across comparisons. Stored ranks are capped at 11, which preserves top-10 membership exactly. Tuned Lens reuses the seven existing translators. The other 56 use the same optimizer, 64 WikiText training records and eight validation records. Training and epoch selection use no benchmark labels.",
    "",
    f"The paper reports 55.2% for J++ at seven depths. Our previous run using the public materials measured 59.60%, and a separate stock CPU run measured 59.53%. All gains in this report use the seven-layer or all-layer score from this experiment. [Authors’ model card](https://huggingface.co/koayon/jpp-lenses#use)",
    "",
    "The seven-layer cross-check compared 3,682 target-by-layer hit indicators per lens against the stored three-GPU reproduction. "
    + " ".join(
        f"{r.lens} agreed on {100 * r.top10_agreement:.2f}%."
        for r in checks.itertuples()
    ),
    "",
    "[All scores and intervals](scores.csv) · [Target-level results](target-ranks.csv.gz) · [Seven-layer audit](endpoint-check.csv) · [Experiment code](experiment-code.zip)",
]
(DIR / "results.md").write_text("\n".join(lines) + "\n")
