"""Swap the same concepts on the frozen Qwen cohort with seven different readers."""

from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import hashlib, json, time
import torch
from sweep import edge, score, last, staged_dispatch, staged_to, save

HERE = Path(__file__).resolve().parent
OUT = edge.ROOT / "results" / HERE.name / "qwen"
STORAGE = Path(__file__).resolve().parents[1] / "cache"
GRID = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0)
METHODS = ("Logit", "Tuned", "J", "R", "vanilla", "all", "producer_50")
sha = lambda raw: hashlib.sha256(raw).hexdigest()
DIGEST = sha(Path(__file__).read_bytes())


# Compare the alternative lens directions against dense J++ and selected Prefix Lens
# edits.


def load_maps(run):
    banks = {}
    for kind in ["J", "R"]:
        path = STORAGE / "jr-kv-v1/local-slices/qwen" / kind / "lens.pt"
        lens = edge.load_lens_file(str(path), hf_model_name=edge.NAMES["qwen"])
        banks[kind] = {
            l: lens.jacobians_L_dict_FN[l].to(device=run.device, dtype=torch.float32)
            for l in run.anchors
        }
        del lens
    saved = torch.load(
        edge.ROOT / "artifacts/Qwen3.6-27B/tuned.pt",
        map_location="cpu",
        weights_only=True,
    )
    # The translator is h + Wh + b. The constant b drops out of the direction.
    banks["Tuned"] = {
        l: torch.eye(5120, device=run.device)
        + saved[l]["weight"].to(device=run.device, dtype=torch.float32)
        for l in run.anchors
    }
    return banks


def prepare(run, old, sites, banks, states):
    # Each batch is a sham row plus three strengths for each method.
    w = [run.model._lm_head.weight[token].float() for token in old["atom_ids"]]
    t = len(old["tokens"])
    prepared = []
    for l in range(63):
        dev = states[l].device
        native = edge.basis(run, l, old["atom_ids"])
        planes = [native] * len(METHODS)
        mask = torch.zeros(len(METHODS), t)
        if l in run.anchors:
            mask[:5, 1:] = 1
            for k, kind in enumerate(METHODS[:4]):
                cols = w if kind == "Logit" else [v @ banks[kind][l] for v in w]
                planes[k] = edge.gpu_transfer(
                    torch.stack([v / v.norm() for v in cols], dim=1), native.device
                )
        mask[5, 1:] = 1
        for i, p in sites:
            if i == l:
                mask[6, p] = 1
        A = edge.gpu_transfer(torch.stack(planes), dev)
        P = torch.linalg.pinv(A)
        # Use clean swapped coordinates as targets even when previous edits
        # have already changed the live residual stream.
        target = (states[l].float() @ P.transpose(1, 2)).flip(-1)

        def expand(m):
            return torch.cat([m[:1], m, m, m], 0)

        gates = expand(mask).to(device=dev).unsqueeze(-1)
        gates[0] = 0
        prepared.append(
            (
                expand(A).transpose(1, 2),
                expand(P).transpose(1, 2),
                expand(target),
                gates,
            )
        )
    return prepared


def forward(run, ids, prepared, scales):
    factors = [0.0] + [s for s in scales for _ in METHODS]
    strengths = {
        d: torch.tensor(factors, device=d).view(-1, 1, 1)
        for d in (torch.device("cuda:0"), torch.device("cuda:1"))
    }
    with ExitStack() as hooks:
        for l, data in enumerate(prepared):

            def edit(module, args, out, data=data):
                y = out[0] if isinstance(out, tuple) else out
                at, pt, target, mask = data
                x = y.float()
                delta = (strengths[y.device] * target - x @ pt) @ at
                updated = (x + delta * mask).to(y.dtype)
                return (updated, *out[1:]) if isinstance(out, tuple) else updated

            hooks.callback(run.model.layers[l].register_forward_hook(edit).remove)
        logits = last(run.model, ids.expand(len(factors), -1).contiguous())
    assert torch.isfinite(logits).all()
    return logits


@torch.no_grad()
def main():
    todo = []
    trials = edge.load_probe_swap_trials(include_controls=False)
    assert len(trials) == 90
    for n, trial in enumerate(trials):
        raw = (edge.OUT / f"{n:03d}.json").read_bytes()
        old = json.loads(raw)
        assert (
            old["index"] == n
            and trial.prompt == old["prompt"]
            and trial.name == old["name"]
        )
        if not old["skip"] and old["clean"]["original_rank"] == 1:
            j = json.loads(
                (
                    edge.ROOT / "results/kv-strength-v1/qwen" / f"{n:03d}.json"
                ).read_bytes()
            )
            assert j["frozen"] == sha(raw) and old["revision"] == edge.REVS["qwen"]
            sites = sorted({(l - 1, p) for l, p in j["plan"]["edges"][:50]})
            assert len(sites) == min(50, len(j["plan"]["edges"])) and all(
                0 <= p < len(old["tokens"]) - 1 and 0 <= l < 63 for l, p in sites
            )
            todo.append((old, sha(raw), sites))
    assert len(todo) == 67 and sum(len(s) for _, _, s in todo) == 2983
    assert sum(7 * (len(d["tokens"]) - 1) for d, _, _ in todo) == 6993
    print("PREFLIGHT", len(todo), METHODS, GRID)
    run = edge.load_qwen()
    banks = load_maps(run)
    run.format_mask = torch.tensor(
        sorted(edge.probe_swap_formatting_token_ids(run.model)),
        device=run.device,
        dtype=torch.long,
    )
    for ix, (old, fingerprint, sites) in enumerate(todo, 1):
        n = old["index"]
        path = OUT / f"{n:03d}.json"
        if path.exists():
            saved = json.loads(path.read_bytes())
            assert saved["digest"] == DIGEST and saved["frozen"] == fingerprint
            continue
        start = time.monotonic()
        with staged_dispatch(), patch.object(torch.Tensor, "to", staged_to):
            ids = run.model.encode(old["prompt"], max_length=512)
            assert ids[0].tolist() == old["tokens"]
            with edge.Capture(run.model, range(63), [], whole=True).hooks() as cap:
                clean = score(run, last(run.model, ids), old)[0]
            prepared = prepare(run, old, sites, banks, cap.states)
            result = dict(
                index=n,
                name=old["name"],
                digest=DIGEST,
                frozen=fingerprint,
                sites=sites,
                archived_clean=old["clean"],
                clean=clean,
                rows=[],
            )
            for offset in range(0, len(GRID), 3):
                group = GRID[offset : offset + 3]
                logits = forward(
                    run, ids, prepared, group + (group[-1],) * (3 - len(group))
                )
                scored = score(run, logits, old)
                if offset == 0:
                    result["sham"] = scored[0]
                assert result["sham"] == scored[0]
                for a, s in enumerate(group):
                    for i, m in enumerate(METHODS):
                        count = (
                            len(sites)
                            if m == "producer_50"
                            else (63 if m == "all" else 7) * (ids.size(1) - 1)
                        )
                        result["rows"].append(
                            dict(
                                method=m,
                                strength=s,
                                n_sites=count,
                                **scored[1 + 7 * a + i],
                            )
                        )
            del prepared, cap
        assert len(result["rows"]) == len(GRID) * len(METHODS)
        save(path, result)
        print(
            "DONE",
            ix,
            "/67",
            n,
            clean["original_rank"],
            result["sham"]["original_rank"],
            round(time.monotonic() - start, 2),
            flush=True,
        )
    print("COMPLETE 67")


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    main()
