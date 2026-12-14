"""Run short, checkpointed preparation stages in a single Slurm allocation."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument(
        "stages",
        nargs="+",
        choices=[
            "grade",
            "router",
            "tuned",
            "time-rlens",
            "time-none",
            "fit-rlens",
            "fit-none",
            "weight-rlens",
            "weight-none",
        ],
    )
    args = p.parse_args()
    tag = args.model.split("/")[-1]
    root = Path("..").resolve()
    for stage in args.stages:
        start = time.monotonic()
        print("starting", stage, args.model, flush=True)
        mode = stage.rpartition("-")[2]
        if stage in ("grade", "router", "tuned"):
            dest = (
                root
                / "results"
                / {"grade": "R1", "router": "R4", "tuned": "T1"}[stage]
                / tag
                / "result.json"
            )
            command = ["scripts/h_prepare.py", stage, args.model]
        else:
            op = stage.split("-")[0]
            dest = (
                root
                / "results"
                / ("R3" if op == "time" else "R4")
                / tag
                / mode
                / op
                / "result.json"
            )
            command = ["scripts/h_fit.py", op, args.model, mode]
            if op == "fit":
                probes = json.loads(
                    (root / "results/R3" / tag / mode / "time/result.json").read_bytes()
                )["timings"]
                good = {int(k): v for k, v in probes.items() if not v["oom"]}
                if not good:
                    raise RuntimeError("No timing probe fits this GPU")
                rows = max(good)
                seconds = sum(good[rows]["seconds"]) / len(good[rows]["seconds"])
                count = 32 if ("3.5" in tag and 64 * seconds > 3000) else 64
                command.extend(["--rows", str(rows), "--prompts", str(count)])
            elif op == "time":
                command.extend(["--rows", "16", "64", "128"])
        if dest.exists():
            if (
                not stage.startswith("time-")
                or len(json.loads(dest.read_text()).get("timings", {})) >= 3
            ):
                print("already complete", stage, flush=True)
                continue
        subprocess.run([sys.executable, *command], check=True)
        print("finished", stage, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main()
