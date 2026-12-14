"""Fit the matched plain-gradient arm and Tuned Lens, then evaluate the full R grid."""

import json, subprocess, sys
from pathlib import Path
import pandas as pd


def main():
    name = "Qwen/Qwen3.5-2B"
    root = Path("..").resolve()
    tag = name.split("/")[-1]

    def run(script, *args):
        subprocess.run([sys.executable, "scripts/" + script, *args], check=True)

    run("h_pipeline.py", name, "time-none", "fit-none", "weight-none", "tuned")
    run("h_score.py", "base-fit", name, "--lens", "Tuned")
    run(
        "h_score.py", "base-test", name, "--lens", "Jpp", "J", "R", "Jpp_noLRP", "Tuned"
    )
    out = root / "artifacts" / tag
    dest = root / "results/R5" / tag
    df = pd.read_csv(dest / "summary.csv", keep_default_na=False)
    primary = df.query('eval=="macro" and k==10 and weighting=="item" and lens=="Jpp"')
    thresholds = primary.set_index("reference")
    outcome = {
        ref: {
            key: float(thresholds.loc[ref, key])
            for key in ["value_pp", "ci_lo_pp", "ci_hi_pp"]
        }
        for ref in ["J", "R"]
    }
    passed = all(v["ci_lo_pp"] > 0 for v in outcome.values())
    outcome.update(gate_R=passed, eight_point_effect=outcome["J"]["value_pp"] >= 8)
    (dest / "gate.json").write_text(json.dumps(outcome, indent=2))
    (dest / "verdict.md").write_text(
        "# Reproduction gate\n\n"
        + f"On {tag}, J++ minus J was {outcome['J']['value_pp']:.2f} percentage points, "
        + f"with a paired 95% interval of {outcome['J']['ci_lo_pp']:.2f} to {outcome['J']['ci_hi_pp']:.2f}. "
        + f"J++ minus R was {outcome['R']['value_pp']:.2f} points, with an interval of "
        + f"{outcome['R']['ci_lo_pp']:.2f} to {outcome['R']['ci_hi_pp']:.2f}. "
        + f"Gate R {'passed' if passed else 'did not pass'}.\n"
    )
    run(
        "jpp_cli.py",
        "evaluate",
        "--hf-model-name",
        name,
        "--layers",
        "3,6,9,12,15,18,21",
        "--lens",
        "logit",
        *[str(out / (key + ".pt")) for key in ["J", "R", "Jpp", "Jpp_noLRP"]],
        "--items",
        "held-out:0",
        "--correctness-csv",
        str(root / "results/R1" / tag / "correctness.csv"),
        "--no-readout-filter",
        "--out",
        str(dest / "full-vocab-ranks.csv"),
    )


if __name__ == "__main__":
    main()
