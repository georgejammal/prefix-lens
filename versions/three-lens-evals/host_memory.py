"""Record Linux host memory high-water marks outside the timed benchmark loop."""

import atexit
import json
import os
import re
import resource
import threading
from pathlib import Path
from time import time

ROOT = Path(__file__).resolve().parents[1] / "results" / "host-memory"


def job_peak_file(job):
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, group = line.split(":", 2)
        if controllers and "memory" not in controllers.split(","):
            continue
        root = Path("/sys/fs/cgroup/memory" if controllers else "/sys/fs/cgroup")
        p = root / group.lstrip("/")
        for parent in (p, *p.parents):
            if re.fullmatch(rf"job[_-]{job}(?:\.scope)?", parent.name):
                f = parent / (
                    "memory.max_usage_in_bytes" if controllers else "memory.peak"
                )
                if f.is_file():
                    return f
    return None


def start(workload):
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    parent = os.environ.get("SLURM_ARRAY_JOB_ID", job)
    shard = os.environ.get("SLURM_ARRAY_TASK_ID", "single")
    dest = ROOT / f"{workload}-{parent}-{shard}-{time():.6f}.json"
    peak_file = job_peak_file(job)
    lock = threading.Lock()
    stopped = threading.Event()

    def save():
        with lock:
            peak = None
            if peak_file:
                try:
                    peak = int(peak_file.read_text())
                except (OSError, ValueError):
                    pass
            row = dict(
                workload=workload,
                parent=parent,
                shard=shard,
                job=job,
                process_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                * 1024,
                job_peak_bytes=peak,
                timestamp=time(),
            )
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dest)

    def sample():
        while not stopped.wait(15):
            save()

    def finish():
        stopped.set()
        save()

    save()
    threading.Thread(target=sample, daemon=True).start()
    atexit.register(finish)
