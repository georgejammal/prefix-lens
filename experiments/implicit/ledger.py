"""Aggregate a Slurm accounting export. Job names and GPU classes only."""

import csv, sys
from pathlib import Path
from collections import Counter

output = Path(__file__).resolve().parents[2] / "outputs/implicit-report"
remedy = {
    "1459088": "CUDA failed to initialize. Recovered in 1459862.",
    "1459092": "Timed out loading weights. Readouts completed in 1459966.",
    "1459906": "Swap time limit. Resumed missing records in 1459966.",
    "1459952": "Singleton calibration poem had no in-task negative. Omitted it only from the interaction fit in 1460052.",
    "1460188": "Vocabulary upcast exceeded one card. Completed remaining stages with tiled linear operations in 1460217.",
}


def main(source):
    events = []
    for r in Path(source).read_text().splitlines():
        i, name, state, elapsed, gpu, *_ = r.split("|")
        if not name.startswith("ip-"):
            continue
        entries = dict(v.split("=") for v in gpu.split(","))
        name_gpu, count = next(
            (k.split(":")[1], int(v))
            for k, v in entries.items()
            if k.startswith("gres/gpu:")
        )
        h, m, s = map(int, elapsed.split(":"))
        events.append(
            dict(
                id=i,
                job=name,
                state=state,
                elapsed=elapsed,
                gpu=name_gpu,
                count=count,
                allocated_gpu_hours=round(count * (h + m / 60 + s / 3600), 4),
                host_ram=entries["mem"],
                recovery=remedy.get(i, ""),
            )
        )
    assert len({r["id"] for r in events}) == len(events) == 28
    print(
        Counter(v["state"] for v in events),
        round(sum(v["allocated_gpu_hours"] for v in events), 2),
    )
    with (output / "allocations.csv").open("w", newline="") as fs:
        w = csv.DictWriter(fs, fieldnames=list(events[0]))
        w.writeheader()
        w.writerows(events)


if __name__ == "__main__":
    main(sys.argv[1])
