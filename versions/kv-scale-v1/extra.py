"""Post-screen check of the largest gains over the weaker single-layer controls."""

import json, hashlib, time
from pathlib import Path
from unittest.mock import patch
import torch
from methods import Plan, VANILLA
from sweep import DIGEST, OUT, edge, staged_dispatch, staged_to, evaluate, save


def settings():
    checks = [VANILLA]
    for base in ["final", "i"]:
        checks.append(Plan(base, 4.0))
        checks.extend(
            Plan(base, 4.0, "fraction", 1.0, 2.0, "all", d)
            for d in ["selected", "other_key", "random_plane", "toward"]
        )
    return checks


@torch.no_grad()
def main():
    trials = edge.load_probe_swap_trials(include_controls=False)
    assert len(trials) == 90
    assert len(list((OUT / "screen").glob("???.json"))) == 90
    cfg = settings()
    run = edge.load_qwen()
    run.format_mask = torch.tensor(
        sorted(edge.probe_swap_formatting_token_ids(run.model)),
        device=run.device,
        dtype=torch.long,
    )
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for n, trial in enumerate(trials):
        path = OUT / "extra" / f"{n:03d}.json"
        raw = (edge.OUT / path.name).read_bytes()
        fingerprint = hashlib.sha256(raw).hexdigest()
        if path.exists():
            d = json.loads(path.read_bytes())
            assert (
                d["sha256"] == DIGEST
                and d["extra_hash"] == sha
                and d["frozen"] == fingerprint
            )
            continue
        start = time.monotonic()
        with staged_dispatch(), patch.object(torch.Tensor, "to", staged_to):
            d = evaluate(run, trial, json.loads(raw), cfg, True)
        prior = json.loads((OUT / "screen" / path.name).read_bytes())
        assert prior["sha256"] == DIGEST and d.get("clean") == prior.get("clean")
        d.update(sha256=DIGEST, extra_hash=sha, frozen=fingerprint, batch=1)
        save(path, d)
        print(
            "DONE extra",
            n + 1,
            trial.name,
            len(d["rows"]),
            round(time.monotonic() - start, 2),
            flush=True,
        )
    print("COMPLETE extra", len(trials), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    main()
