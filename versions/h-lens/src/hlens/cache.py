"""Share a complete upstream residual cache between concurrent Slurm readers."""

import fcntl
import os
from pathlib import Path


def readout_cache(runner, items, path, model_name):
    path = Path(path)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if path.exists():
            return runner.record_residuals(
                items, cache_path=str(path), hf_model_name=model_name
            )
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.part")
        try:
            cached = runner.record_residuals(
                items, cache_path=None, hf_model_name=model_name
            )
            cached.save(tmp)
            tmp.replace(path)
            return cached
        finally:
            tmp.unlink(missing_ok=True)
