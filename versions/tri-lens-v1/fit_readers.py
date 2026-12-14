"""Fit on disjoint calibration splits. The scorer receives only frozen vectors."""

import sys, time
import torch
from collect_olmo import HERE, OUT, CACHE, load
from common import read, save, STORE, start, ROOT
from screen import commit, decoder, score
from representation import signature, rms
from learners import fit, predict


def chunks(meta, cache, split):
    cases = meta["sets"][split]
    for i in range(0, len(cases), 16):
        group = cases[i : i + 16]
        rec = read(cache / meta["signature"] / f"{split}-{i:03d}.pt")
        assert rec["signature"] == meta["signature"] and rec["index"] == i
        assert rec["items"] == [c["item"] for c in group]
        assert rec["ck"].min() > 0.98
        yield (
            i,
            group,
            rec["z"].cuda().float(),
            rec["x"].cuda().float(),
            rec["ck"],
            rec["hits"],
        )


def main(name):
    start()
    assert name in ["olmo", "qwen"]
    dest = OUT.parent / name
    cache = CACHE.parent / name
    meta = load(dest / "manifest.json")
    assert load(dest / "complete.json")["signature"] == meta["signature"]
    sig = signature(
        HERE / "binding.py",
        HERE / "implicit.py",
        HERE / "contextual.py",
        HERE / "learners.py",
        HERE / "fit_readers.py",
        dest / "manifest.json",
    )
    n = 31 if name == "olmo" else 63
    chosen = meta.get("arms", ["context", "binding", "binding_skip", "implicit"])
    if name == "olmo":
        norm, head = decoder("olmo", "cuda", read(STORE / "olmo/decoder.pt"))
        gain = norm.weight.detach().float()
    else:
        # All transports were cached by the collector. Load only the two decoder tensors.
        from importlib import import_module
        from safetensors import safe_open

        cfg = load(ROOT / "artifacts/depth-grid/decoder.json")
        assert (
            cfg["revision"] == "1cda14dd71a3f47115850eb790f416f165da1cb5"
            and cfg["norm_class"] == "Qwen3_5RMSNorm"
        )
        assert set(meta["mask"]) == set(cfg["excluded"])

        def tensor(part):
            with safe_open(cfg[part + "_shard"], framework="pt", device="cpu") as f:
                return f.get_tensor(cfg[part + "_key"]).to("cuda", torch.bfloat16)

        head = tensor("head")
        norm = getattr(import_module(cfg["norm_module"]), cfg["norm_class"])(
            head.size(1), eps=cfg["eps"]
        )
        norm.to(device="cuda", dtype=head.dtype).load_state_dict(
            {"weight": tensor("norm")}
        )
        norm.eval()
        gain = 1 + norm.weight.detach().float()
    norm.requires_grad_(False)
    head = head.detach()
    assert head.dtype == torch.bfloat16
    layer = torch.tensor([j for j, h in meta["heads"]], device="cuda")
    assert len(layer) == 64 and int(layer.max()) < n
    models, losses, training = {}, {}, {}
    t = time.monotonic()
    for variant in chosen:
        if variant == "context":
            continue
        splits = ["same_fit"] if variant == "implicit" else ["dev", "fit"]
        labels, states, heads = [], [], []
        for split in splits:
            for _, cases, z, x, _, _ in chunks(meta, cache, split):
                labels.extend(cases)
                states.append(rms(z))
                heads.append(x[:, 0].contiguous())
        training[variant] = {s: len(meta["sets"][s]) for s in splits}
        models[variant], losses[variant] = fit(
            variant, torch.cat(states), torch.cat(heads), layer, labels, head, gain
        )
        print(
            "FIT",
            variant,
            training[variant],
            losses[variant][0],
            losses[variant][-1],
            time.monotonic() - t,
        )
        del states, heads
    save(
        dest / "fit.pt",
        {k: {a: p.cpu() for a, p in m.state_dict().items()} for k, m in models.items()},
    )
    budgets = {"jpp": n, "base": 64, **{k: 64 for k in chosen}}
    save(
        dest / "fit.json",
        dict(
            signature=sig,
            features=meta["signature"],
            losses=losses,
            training=training,
            projections=budgets,
            selection_projections=0,
        ),
    )
    masks = {
        k: torch.tensor(meta[k], device="cuda", dtype=torch.long)
        for k in ["mask", "amask"]
    }
    out = dest / "eval"
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for split in ["test", "official", "contrast", "same_test"]:
            for i, cases, z, x, check, hits in chunks(meta, cache, split):
                # One set of vectors is shared by all targets in this prompt.
                # The vocabulary scorer is the first step that receives test labels.
                vectors = predict(z, x[:, 0], x[:, 1], layer, models)
                for j, c in enumerate(cases):
                    file = out / f"{split}-{i + j:03d}.npz"
                    labels = c["labels"]
                    mask = masks["amask" if c["task"] == "arithmetic" else "mask"]
                    ranks = {}
                    for arm, count in budgets.items():
                        # One independent method. Never select across arms for a prompt.
                        batch = vectors[arm][j]
                        assert batch.shape == (count, head.size(1)) and count <= 100
                        ranks[arm] = (
                            score(norm, head, mask, batch, labels, 64).cpu().numpy()
                        )
                    commit(
                        file,
                        index=i + j,
                        signature=sig,
                        task=c["task"],
                        item=c["item"],
                        targets=list(labels),
                        coverage=int(hits[j]),
                        min_cos=float(check[j]),
                        **ranks,
                    )
                if i % 64 == 0 or i + len(cases) == len(meta["sets"][split]):
                    print("SCORED", split, i + len(cases), time.monotonic() - t)
    save(
        dest / "done.json",
        dict(signature=sig, peak_GB=torch.cuda.max_memory_allocated() / 1e9),
    )
    print("DONE", sig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "olmo")
