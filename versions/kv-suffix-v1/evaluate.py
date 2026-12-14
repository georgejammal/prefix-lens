"""Full suffix grid and exact strength-3 replays using one shared Qwen allocation."""

from pathlib import Path
from unittest.mock import patch
import hashlib, json, time
import torch
import sweep
from sweep import edge, score, staged_dispatch, staged_to, save
from plans import ROWS, GRID, FROZEN, select, runners, masks

HERE = Path(__file__).resolve().parent
OUT = edge.ROOT / "results" / HERE.name / "qwen"
sha = lambda raw: hashlib.sha256(raw).hexdigest()
DIGEST = sha((HERE / "plans.py").read_bytes() + (HERE / "evaluate.py").read_bytes())


@torch.no_grad()
def main():
    assert sha(Path(edge.__file__).read_bytes()) == FROZEN
    assert (
        sha(Path(sweep.__file__).read_bytes())
        == "9d5a6f757b2ae71c84f3f62651feef0f6051d9a92553cddac83b84082b54b1a2"
    )
    trials = edge.load_probe_swap_trials(include_controls=False)
    assert len(trials) == 90
    todo = []
    for n, trial in enumerate(trials):
        raw = (edge.OUT / f"{n:03d}.json").read_bytes()
        old = json.loads(raw)
        assert (
            old["index"] == n
            and trial.name == old["name"]
            and trial.prompt == old["prompt"]
        )
        if not old["skip"] and old["clean"]["original_rank"] == 1:
            assert old["revision"] == edge.REVS["qwen"]
            todo.append((old, sha(raw), select(old)))
    assert (
        len(todo) == 67 and sum(d["clean"]["swap_rank"] > 5 for d, _, _ in todo) == 58
    )
    print("PREFLIGHT", len(todo), GRID, ROWS)
    jobs = runners()
    run = edge.load_qwen()
    run.format_mask = torch.tensor(
        sorted(edge.probe_swap_formatting_token_ids(run.model)),
        device=run.device,
        dtype=torch.long,
    )
    for ix, (old, fingerprint, plan) in enumerate(todo, 1):
        n = old["index"]
        path = OUT / f"{n:03d}.json"
        if path.exists():
            res = json.loads(path.read_bytes())
            assert res["digest"] == DIGEST and res["frozen"] == fingerprint
            continue
        start = time.monotonic()
        with staged_dispatch(), patch.object(torch.Tensor, "to", staged_to):
            ids = run.model.encode(old["prompt"], max_length=512)
            assert ids[0].tolist() == old["tokens"]
            H, E = masks(plan, ids.size(1))
            res = dict(
                index=n,
                name=old["name"],
                source=old["source"],
                target=old["target"],
                digest=DIGEST,
                frozen=fingerprint,
                plan=plan,
                archived_clean=old["clean"],
                site_counts={
                    name: [int(H[:, r].sum()), int(E[:, r].sum())]
                    for r, name in enumerate(ROWS)
                },
                rows=[],
                checks={},
            )
            for group, runner in jobs:
                prompt = runner.Joint(run, ids, old, plan)
                clean = score(run, prompt.original, old)[0]
                res.setdefault("clean", clean)
                for step, s in enumerate(runner.GRID):
                    out = score(run, prompt.forward(step), old)
                    res.setdefault("paired_clean", out[0])
                    assert res["paired_clean"] == out[0]
                    diag = prompt.diagnostics()
                    for r, name in enumerate(runner.ROWS[1:], 1):
                        row = dict(
                            method=name,
                            strength=s,
                            **out[r],
                            residual_l2=diag["H"][r],
                            attention_l2=diag["E"][r],
                        )
                        if name == "vanilla" and group != "suffix":
                            res["checks"][group] = row
                        else:
                            res["rows"].append(row)
                del prompt
        assert (
            len(res["rows"]) == 168
            and len(set((x["method"], x["strength"]) for x in res["rows"])) == 168
        )
        save(path, res)
        print(
            "DONE",
            ix,
            "/67",
            n,
            old["name"],
            "hits",
            len(plan["hits"]),
            "H",
            len(plan["current"]),
            "E",
            len(plan["edges"]),
            "ranks",
            clean["original_rank"],
            out[0]["original_rank"],
            "secs",
            round(time.monotonic() - start, 2),
            "peak_GB",
            [round(torch.cuda.max_memory_allocated(i) / 1e9, 2) for i in range(2)],
            flush=True,
        )
    print("COMPLETE 67")


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    main()
