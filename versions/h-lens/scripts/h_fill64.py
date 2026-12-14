"""Resume an independent segment of the 64-position calibration response."""

import argparse
import fcntl
from pathlib import Path
import subprocess
import sys

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("first", type=int)
p.add_argument("last", type=int)
p.add_argument("--calibration", type=int, choices=[64, 256], default=64)
a = p.parse_args()
root = Path("..").resolve()
dest = (
    root
    / "results/E2"
    / a.model.split("/")[-1]
    / f"calibration-{a.calibration}/contractions"
)
dest.mkdir(exist_ok=True, parents=True)
with (dest / f"{a.first}-{a.last}.lock").open("a") as guard:
    fcntl.flock(guard, fcntl.LOCK_EX)
    for split in ["fit", "held-out"]:
        if not (dest / f"{split}-{a.first}-{a.last}" / "result.json").exists():
            subprocess.run(
                [
                    sys.executable,
                    "scripts/h_full.py",
                    a.model,
                    split,
                    "--calibration",
                    str(a.calibration),
                    "--fill-points",
                    str(a.first),
                    str(a.last),
                ],
                check=True,
            )
