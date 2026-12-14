"""Small-batch fitting screen. Each configuration has its own 200-candidate allowance."""

import json, time, sys
from collections import defaultdict
import numpy as np
import torch
from methods import project, rms, decode
from score import weights
from source_data import (
    BENCH,
    FIT,
    OUT,
    SAVE,
    raw,
    load,
    freeze,
    commit,
    save_pt,
    cache,
)
from proposals import LENSES, BUDGETS, select, summarize, backgrounds, grid, pilot


def views(x, maps):
    x = x.to("cuda", torch.float32)
    return dict(
        logit=rms(x.transpose(0, 1).contiguous()),
        jpp=project(x, maps, list(range(len(x)))),
    )


def load_bank(m, maps):
    f = SAVE / "bank" / f"{m}.pt"
    if f.is_file():
        return {k: v.cuda() for k, v in load(f).items()}
    examples = json.loads((BENCH / f"{m}.json").read_text())
    exclude = {(r["task"], r["item"]) for r in examples}
    fit = set()
    b = defaultdict(list)
    for i in range(FIT[m]):
        x, r = raw(m, True, i)
        key = r["task"], r["item"]
        assert key not in exclude and key not in fit
        fit.add(key)
        for k, z in views(x, maps).items():
            b[k].append(summarize(z))
    b = {k: torch.stack(v) for k, v in b.items()}
    save_pt(f, {k: v.cpu() for k, v in b.items()})
    return b


def prep(m):
    torch.set_float32_matmul_precision("highest")
    print("BOOT", m, torch.cuda.get_device_name(), flush=True)
    head, gain, maps, mask = weights(m)
    assert set(mask.tolist()) == set(
        json.loads((BENCH / "vocabulary-mask.json").read_text())[m]
    )
    bank = load_bank(m, maps)
    return (head, gain, mask), maps, bank


def predict(z, bg, cfg, decoder, builder=grid):
    # Batch independent methods together for GEMM, without sharing their predictions.
    vectors, infos = zip(*(builder(z, *bg, c) for c in cfg.values()))
    assert all(v.shape == (200, z.shape[-1]) for v in vectors)
    v = torch.cat(vectors)
    assert torch.isfinite(v).all()
    ids = decode(v, *decoder).cpu().numpy().reshape(len(cfg), 200, 10)
    chosen = np.stack([select(x) for x in ids])
    return dict(ids=ids, chosen=chosen, trace=torch.stack(infos).cpu().numpy())


def hit_scores(record, labels):
    ids, idx = record["ids"], record["chosen"]
    exact = ids[np.arange(len(ids))[:, None], idx]
    assert exact.shape[1:] == (100, 10)
    hits = []
    for forms in labels.values():
        found = np.isin(exact, forms).any(-1)
        hits.append(np.stack([found[:, :k].any(-1) for k in BUDGETS], 1))
    return np.mean(hits, 0)


def summarize_scores(scores, cfg):
    mean = np.stack([np.mean(v, axis=0) for v in scores.values()]).mean(0)
    return {
        key: [round(x * 100, 5) for x in row]
        for key, row in zip(cfg, mean, strict=True)
    }


def run_fit(m, stage, cfg, params, builder=grid, native=False):
    decoder, maps, bank = params
    folder = OUT / m / stage
    sig = freeze(folder / "plan.json", cfg)
    results = {}
    start = time.time()
    track = {k: defaultdict(list) for k in LENSES}
    for i in range(FIT[m]):
        x, r = raw(m, True, i)
        path = SAVE / stage / m / "fit" / f"{i:03d}.npz"
        if not path.exists():
            data = {"signature": sig}
            ctx = ()
            if native:
                extra = load(cache(m, True, i))
                assert extra["ids"] == r["ids"]
                ctx = (
                    {
                        k: v.cuda() if torch.is_tensor(v) else v
                        for k, v in extra.items()
                    },
                    maps,
                )
            for lens, z in views(x, maps).items():
                bg = backgrounds(z, bank[lens], i)
                record = predict(
                    z,
                    bg + ctx + ((lens,) if native else ()),
                    cfg[lens],
                    decoder,
                    builder,
                )
                data.update({lens + k: v for k, v in record.items()})
            commit(path, data)
        with np.load(path) as data:
            assert str(data["signature"]) == sig
            for lens in LENSES:
                rec = {k: data[lens + k] for k in ["ids", "chosen"]}
                track[lens][r["task"]].append(hit_scores(rec, r["labels"]))
        if i % 10 == 0:
            print(
                stage, "fit", i, "/", FIT[m], round(time.time() - start, 1), flush=True
            )
    for lens in LENSES:
        assert len(track[lens]) == 5
        result = summarize_scores(track[lens], cfg[lens])
        results[lens] = result
        print(
            "LEADER",
            lens,
            sorted(result.items(), key=lambda k: -k[1][-1])[:4],
            flush=True,
        )
    commit(folder / "feedback.json", results)
    print(
        "DONE",
        stage,
        "peak GB",
        round(torch.cuda.max_memory_allocated() / 1e9, 3),
        flush=True,
    )
    return results


@torch.inference_mode()
def main(m, name):
    params = prep(m)
    run_fit(m, name, {k: pilot() for k in LENSES}, params)


if __name__ == "__main__":
    main(*sys.argv[1:])
