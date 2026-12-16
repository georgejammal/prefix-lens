"""Restore the recorded Slurm outputs in an isolated directory, then replay on CPU."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA_COMMIT = "a96df873e793d34155b909cd172a73faedd2a19d"
REMOTE = f"https://raw.githubusercontent.com/georgejammal/prefix-lens/{DATA_COMMIT}"
SOURCES = {
    "roles": "role-attention-v1",
    "implicit": "implicit-v1",
    "format": "format-audit-v1",
}


def verify_record(path, item):
    """Check size and digest before opening a compressed archive."""
    if path.stat().st_size != item["size"]:
        raise ValueError(f"Incomplete shard {path}")
    with path.open("rb") as data:
        if hashlib.file_digest(data, "sha256").hexdigest() != item["sha256"]:
            raise ValueError(f"Checksum mismatch in {path}")


def fetch(item, cache, offline):
    relative = item["file"]
    path = cache / relative
    if path.exists():
        verify_record(path, item)
        return path
    if offline:
        raise FileNotFoundError(f"Missing offline data file {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading", relative, flush=True)
    for attempt in range(3):
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
                temp = Path(target.name)
                with urlopen(f"{REMOTE}/{relative}", timeout=120) as data:
                    shutil.copyfileobj(data, target)
            verify_record(temp, item)
            temp.replace(path)
            return path
        except (ValueError, OSError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)
        finally:
            if "temp" in locals():
                temp.unlink(missing_ok=True)


def unpack(path, dest):
    """Allow only regular files rooted under outputs and reject overlapping shards."""
    with tarfile.open(path, "r:*") as bundle:
        for member in bundle:
            p = Path(member.name)
            if (
                not member.isfile()
                or not p.parts
                or p.parts[0] != "outputs"
                or ".." in p.parts
            ):
                raise ValueError(f"Unsafe member {member.name!r}")
            out = dest / p
            out.parent.mkdir(parents=True, exist_ok=True)
            with bundle.extractfile(member) as source, out.open("xb") as target:
                shutil.copyfileobj(source, target)


def stage(dest):
    """Recreate the layout used by the original collectors without copying model weights twice."""
    work = dest / "work"
    for study, subdir in SOURCES.items():
        shutil.copytree(
            HERE / study,
            work / subdir,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    frozen = work / "implicit-v1/frozen"
    frozen.mkdir()
    for src in ["benchmark", "weights", "versions", "prefix_lens.py"]:
        (frozen / src).symlink_to(REPO / src, target_is_directory=(REPO / src).is_dir())
    (work / "jpp_lens").symlink_to(
        REPO / "third_party/jpp_lens", target_is_directory=True
    )
    (dest / "prefix-lens").symlink_to(REPO, target_is_directory=True)
    (dest / "outputs").mkdir()
    return work


def check_tables(stored, fresh, skip=()):
    """Compare every published table against the regenerated records, ignoring newline style."""
    checked = 0
    for gold in sorted(stored.glob("*.csv")):
        if gold.name in skip:
            continue
        sample = fresh / gold.name
        with gold.open(newline="") as left, sample.open(newline="") as right:
            if list(csv.reader(left)) != list(csv.reader(right)):
                raise ValueError(f"Different table {gold.name}. See {sample}")
        checked += 1
    if not checked:
        raise RuntimeError(f"No reference tables in {stored}")
    print(f"Verified {checked} published tables in {stored.name}", flush=True)


def run(study, dest, cache, offline):
    if not __debug__:
        raise RuntimeError(
            "Enable Python assertions when replaying the scientific checks."
        )
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(
            f"Choose an empty output directory. {dest} already contains files."
        )
    work = stage(dest)
    print(f"Run directory {dest}", flush=True)
    wanted = set(SOURCES) if study == "all" else {study}
    if study == "prepare":
        return
    data = set(wanted)
    if "format" in data:
        data.add("implicit")  # archived native and V100 eligibility controls
    for item in json.loads((HERE / "records.json").read_text()):
        if item["file"].split("/")[1] in data:
            unpack(fetch(item, cache, offline), dest)

    env = dict(os.environ)
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")

    def invoke(kind, script):
        subprocess.run(
            [sys.executable, script + ".py"],
            cwd=work / SOURCES[kind],
            check=True,
            env=env,
        )

    if "roles" in wanted:
        subprocess.run(
            ["bash", str(work / SOURCES["roles"] / "rebuild.sh")],
            cwd=dest,
            check=True,
            env=env,
        )
        check_tables(
            REPO / "results/roles/tables", dest / "outputs/role-attention-v1/tables"
        )
    if "implicit" in wanted:
        for script in ["rebuild", "verify", "examples"]:
            invoke("implicit", script)
        check_tables(
            REPO / "results/implicit-report",
            dest / "outputs/implicit-report",
            skip={"allocations.csv"},
        )
    if "format" in wanted:
        for script in ["compare", "test_audit", "report"]:
            invoke("format", script)
        check_tables(REPO / "results/format-audit-v1", dest / "outputs/format-audit-v1")
    print(f"Replayed {study}. Results are in {dest / 'outputs'}.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "study", choices=[*SOURCES, "all", "prepare"], nargs="?", default="roles"
    )
    cli.add_argument("--out", type=Path, help="An empty destination for the staged run")
    cli.add_argument(
        "--cache",
        type=Path,
        default=REPO / "runs/cache",
        help="Directory containing the records/ folder",
    )
    cli.add_argument(
        "--offline", action="store_true", help="Require a complete local cache"
    )
    config = cli.parse_args()
    out = config.out or REPO / "runs" / config.study
    run(config.study, out.resolve(), config.cache.resolve(), config.offline)
