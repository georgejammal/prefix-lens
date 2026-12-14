"""Lock the primary comparison from fit data and measured cost, then open held-out ranks once."""

import argparse, fcntl, json, subprocess, sys, time
from pathlib import Path
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--root", default="..")
    p.add_argument("--secondary", action="store_true")
    p.add_argument("--budget", type=int, default=2700)
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    root = Path(args.root).resolve()
    tag = args.model.split("/")[-1]
    base = root / "results"
    out = root / "artifacts" / tag
    guard = None
    if not args.prepare_only:
        guard = (out / "confirm-scoring.lock").open("a")
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
        if (
            (base / "E1" / tag / "result.json").exists()
            and (base / "P4" / tag / "result.json").exists()
            and (
                not args.secondary
                or (base / "E1" / tag / "family-result.json").exists()
            )
        ):
            return

    def run(script, *options):
        subprocess.run([sys.executable, "scripts/" + script, *options], check=True)

    timing = base / "HFULL" / tag / "fit/rlens/timing.csv"
    trial = json.loads((base / "R1" / tag / "result.json").read_text())
    f = sum(trial["counts"]["fit"].values())
    h = sum(trial["counts"]["held-out"].values())
    measurement = None
    files = {}
    if timing.exists():
        df = pd.read_csv(timing)
        per = df.groupby("cal").seconds.sum()
        if len(per):
            measurement = float(per.median()) * (h / f + 1)
            for n in (1, 2, 4, 8, 16):
                if (
                    out / f"full-fit-rlens-n{n}.pt"
                ).exists() and n * measurement < args.budget:
                    files[n] = "full"
    if files:
        n = max(files)
        kind = "full"
    else:
        feasible = [
            n for n in [1, 4, 8, 16] if (out / f"curvature-rlens-r4-n{n}.pt").exists()
        ]
        if not feasible:
            raise RuntimeError("no feasible calibrated H candidate")
        n = max(feasible)
        kind = "projected"
    d = base / "selection" / tag
    d.mkdir(parents=True, exist_ok=True)
    lock = d / "locked.json"
    if args.secondary and not (base / "bias" / tag / "locked.json").exists():
        run("h_background.py", args.model, "select")
    if not lock.exists():
        (d / "timing-choice.json").write_text(
            json.dumps(
                {
                    "kind": kind,
                    "n": n,
                    "total_fit_and_test_seconds_per_calibration_point": measurement,
                    "measured_fit_items": f,
                    "held_out_items": h,
                    "budget_seconds": args.budget,
                },
                indent=2,
            )
        )
        run(
            "h_score.py",
            "select",
            args.model,
            "--kind",
            kind,
            "--n",
            str(n),
            "--rank",
            "4",
        )
    from h_response import freeze as freeze_nonzero

    freeze_nonzero(d)
    if (
        tag == "Qwen3-1.7B-Base"
        and not (base / "router-quadratic" / tag / "locked.json").exists()
    ):
        run("h_router_quadratic.py", "select")
    frozen = json.loads(lock.read_text())
    kind = frozen["kind"]
    n = frozen["n"]
    if kind == "full" and not (out / f"full-held-out-rlens-n{n}.pt").exists():
        run(
            "h_full.py", args.model, "held-out", "--calibration", str(n), "--chunk", "8"
        )
    if args.prepare_only:
        return
    if not (base / "E1" / tag / "result.json").exists():
        run("h_score.py", "test", args.model)
    if args.secondary:
        if not (base / "bias" / tag / "test-result.json").exists():
            run("h_background.py", args.model, "test")
        if not (base / "E1" / tag / "family-result.json").exists():
            run("h_family.py", args.model)
    if (out / "contributions-fit-rlens").exists() and not (
        base / "P4" / tag / "result.json"
    ).exists():
        run("h_snr.py", args.model)


if __name__ == "__main__":
    main()
