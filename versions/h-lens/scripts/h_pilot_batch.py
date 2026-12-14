"""Run the budgeted pilot measurements with persistent per-experiment results."""

import argparse, subprocess, sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("part", choices=["intervention", "association", "base"])
    a = p.parse_args()
    stages = {
        "intervention": [
            ("P1", "h_pilot.py", ["--pairs", "300", "--cal", "4", "--chunk", "8"]),
            ("P2", "h_intervention.py", []),
        ],
        "association": [
            ("P3", "h_mediation.py", ["--pairs", "160", "--per-kind", "2"]),
            ("P5", "h_experts.py", ["--positions", "192"]),
        ],
        "base": [
            ("P1", "h_pilot.py", ["--pairs", "80", "--cal", "4", "--chunk", "8"]),
            ("P3", "h_mediation.py", ["--pairs", "128", "--per-kind", "2"]),
        ],
    }
    if (
        a.part == "intervention"
        and not (
            Path("../results/bias") / a.model.split("/")[-1] / "locked.json"
        ).exists()
    ):
        subprocess.run(
            [sys.executable, "scripts/h_background.py", a.model, "select"], check=True
        )
    if (
        a.part == "intervention"
        and not (
            Path("../results/R2") / a.model.split("/")[-1] / "result.json"
        ).exists()
    ):
        subprocess.run(
            [
                sys.executable,
                "scripts/h_score.py",
                "base-fit",
                a.model,
                "--lens",
                "Jpp",
                "R",
                "Tuned",
            ],
            check=True,
        )
    for phase, script, opts in stages[a.part]:
        dest = Path("../results") / phase / a.model.split("/")[-1] / "result.json"
        if dest.exists():
            continue
        print("starting", phase, flush=True)
        subprocess.run(
            [sys.executable, "scripts/" + script, a.model, *opts], check=True
        )
        print("completed", phase, flush=True)


if __name__ == "__main__":
    main()
