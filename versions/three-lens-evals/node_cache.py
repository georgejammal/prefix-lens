"""Share verified checkpoint shards between workers on the same compute node."""

import fcntl
import hashlib
import os
import shutil
from pathlib import Path


def local_checkpoint(folder, lens_file):
    source = Path(folder)
    lens = Path(lens_file)
    parent = Path("/bd/tmp")
    if not parent.is_dir() or not os.access(parent, os.W_OK):
        return folder, lens_file
    root = parent / f"hlens-{os.getuid()}"
    root.mkdir(mode=0o700, exist_ok=True)
    if (
        root.is_symlink()
        or root.stat().st_uid != os.getuid()
        or root.stat().st_mode & 0o077
    ):
        raise PermissionError(f"Unexpected owner or permissions for {root}")
    dest = root / source.name
    dest.mkdir(exist_ok=True)
    inputs = [(p, dest / p.name) for p in source.iterdir() if p.is_file()]
    inputs.append((lens, dest / f"{lens.resolve().name}.pt"))
    with (dest / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = dest / ".copy-in-progress"
        path.unlink(missing_ok=True)
        missing = [
            (src, out)
            for src, out in inputs
            if not out.is_file() or out.stat().st_size != src.stat().st_size
        ]
        if sum(src.stat().st_size for src, _ in missing) > shutil.disk_usage(dest).free:
            print("Using original checkpoint, insufficient local space", flush=True)
            return folder, lens_file
        for src, out in missing:
            # Hugging Face uses SHA-256 blob names for the large weight files.
            expected = src.resolve().name
            try:
                shutil.copyfile(src, path)
                if path.stat().st_size != src.stat().st_size:
                    raise IOError(f"Incomplete copy of {src}")
                if len(expected) == 64:
                    with path.open("rb") as stream:
                        if (
                            hashlib.file_digest(stream, "sha256").hexdigest()
                            != expected
                        ):
                            raise IOError(f"Digest mismatch for {src}")
                path.replace(out)
            finally:
                path.unlink(missing_ok=True)
            print("Cached", src.name, flush=True)
    return str(dest), str(inputs[-1][1])
