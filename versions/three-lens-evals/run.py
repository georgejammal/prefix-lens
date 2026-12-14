import argparse
import json
import os
import resource
from pathlib import Path
import sys

if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] in ("qwen", "olmo"):
    from host_memory import start

    start(sys.argv[1] + "-" + sys.argv[2])

import numpy as np
import torch
from lens_evals.eval_utils import candidate_token_ids, formatting_token_ids_of
from core import Reader, STORE, RESULT, NAMES, REVISIONS, LENS_REVISIONS
from tasks import suppression, arith, arithmetic_foils, ARITH, CARRIERS, TOPICS
from swaps import swap, swap_sweep, TRIALS

TASKS = {
    "suppression": (suppression, len(CARRIERS) * len(TOPICS)),
    "arithmetic": (arith, len(ARITH)),
    "swap": (swap, len(TRIALS)),
    "swap-sweep": (swap_sweep, len(TRIALS)),
}


@torch.inference_mode()
def main(model, task, shards, shard):
    torch.set_float32_matmul_precision("highest")
    dest = RESULT / model / task
    dest.mkdir(parents=True, exist_ok=True)
    fn, n = TASKS[task]
    pending = [
        i for i in range(shard, n, shards) if not (dest / f"{i:03d}.json").exists()
    ]
    if not pending:
        return
    reader = Reader(model)
    if task == "arithmetic":
        words = {
            w for it in ARITH for w in (*it["intermediates"], *arithmetic_foils(it)[:2])
        }
        spare = {
            j
            for w in words
            for j in candidate_token_ids(reader.tok, w, expand_order_ops_synonyms=True)
        }
        reader.arith_mask = torch.tensor(
            sorted(reader.excluded - spare), device="cuda", dtype=torch.long
        )
    if task in ("swap", "swap-sweep"):
        reader.format_ids = formatting_token_ids_of(reader.tok, len(reader.head))
    for i in pending:
        print("Starting item", model, task, i, flush=True)
        archive = {}
        if task == "swap-sweep":
            source = RESULT / model / "swap" / f"{i:03d}.json"
            expected = dict(
                index=i,
                model=NAMES[model],
                revision=REVISIONS[model],
                lens_revision=LENS_REVISIONS[model],
                seven_layers=reader.seven,
                all_layers=reader.full,
            )
            if not source.is_file():
                source = dest / "selections" / f"{i:03d}.json"
            previous = json.loads(source.read_text()) if source.is_file() else None
            if previous is not None and any(
                previous.get(k) != v for k, v in expected.items()
            ):
                raise ValueError(f"Saved tuple provenance mismatch in {source}")

            def save_selection(record):
                source.parent.mkdir(parents=True, exist_ok=True)
                tmp = source.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_text(json.dumps(dict(record, **expected), allow_nan=False))
                tmp.replace(source)

            data = fn(reader, i, archive, previous, save_selection)
            data["selection_source"] = str(source) if source.is_file() else None
        else:
            data = fn(reader, i, archive)
        data.update(
            model=NAMES[model],
            revision=REVISIONS[model],
            lens_revision=LENS_REVISIONS[model],
            seven_layers=reader.seven,
            all_layers=reader.full,
            index=i,
            task=task,
        )
        filename = f"{i:03d}"
        if task != "swap-sweep":
            bank = STORE / "candidates" / model / task
            bank.mkdir(parents=True, exist_ok=True)
            tmp = bank / f".{filename}.{os.getpid()}.tmp"
            with tmp.open("wb") as f:
                np.savez_compressed(f, **archive)
            tmp.replace(bank / (filename + ".npz"))
        tmp = dest / f".{filename}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(data, allow_nan=False))
        tmp.replace(dest / (filename + ".json"))
        peak_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2)
        print(
            "saved", model, task, i, f"peak process RSS {peak_gib:.2f} GiB", flush=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=NAMES)
    p.add_argument("task", choices=TASKS)
    p.add_argument("shards", type=int)
    p.add_argument(
        "--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    )
    a = p.parse_args()
    main(a.model, a.task, a.shards, a.shard)
