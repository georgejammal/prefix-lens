"""Frozen Prefix Lens, 1,000 pairs restricted to seven full-attention blocks."""

from pathlib import Path
import json, hashlib, sys, time
import numpy as np
import torch
import run as scoring
from experiment import Run, ROOT, REVS, NAMES
from reader import Capture, rms
from plan import draw, LAYERS, BUDGET

HERE = Path(__file__).resolve().parent
SIG = hashlib.sha256(
    Path(__file__).read_bytes() + (HERE / "plan.py").read_bytes()
).hexdigest()


def model_layers(kind):
    folder = (
        ROOT
        / "hf/hub"
        / ("models--" + NAMES[kind].replace("/", "--"))
        / "snapshots"
        / REVS[kind]
    )
    config = json.loads((folder / "config.json").read_text())
    config = config.get("text_config", config)
    return [
        i for i, t in enumerate(config["layer_types"][:-1]) if t == "full_attention"
    ]


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def get_states(kind, live, i, case, chosen):
    name = f"{i:03d}.pt"
    raw = load(scoring.STORE / "readout-ablation-v2" / kind / name)
    assert raw["revision"] == REVS[kind] and all(
        raw[k] == case[k] for k in ("index", "item", "task")
    )
    length = len(raw["ids"])
    assert length == case["length"]
    if kind == "qwen":
        # Reuse the frozen gated writes and the same block outputs as Figure 1.
        native = load(scoring.STORE / "route-search-v2/native/qwen/test" / name)
        assert native["revision"] == REVS[kind] and native["ids"] == raw["ids"]
        src = list(native["layers"])
        assert raw["layers"] == list(range(63))
        h = raw["current"][chosen].cuda().bfloat16()
        writes = (
            native["write"][[src.index(j) for j in chosen], :length].cuda().bfloat16()
        )
    else:
        ids = torch.tensor([raw["ids"]], device=live.model.input_device)
        cache = live.forward(ids[:, :-1]).past_key_values
        with Capture(live.model, chosen, chosen).hooks() as cap:
            live.forward(ids[:, -1:], cache)
        h = torch.cat([cap.states[j] for j in chosen])
        writes = torch.stack([cap.writes(j, np.arange(length), length) for j in chosen])
    assert writes.shape == (7, length, h.size(1)) and h.shape[0] == 7
    return raw["ids"], raw["labels"], h, writes


def mix(kind, h, writes, maps, coords):
    chosen = LAYERS[kind]
    loc = {j: l for l, j in enumerate(chosen)}
    device = maps.device
    left = torch.tensor([loc[a] for a in coords[:, 0]], device=device)
    right = torch.tensor([loc[b] for b in coords[:, 1]], device=device)
    lag = torch.as_tensor(coords[:, 2], device=device, dtype=torch.long)
    if kind == "qwen":
        z = torch.bmm(h.float()[:, None], maps.transpose(1, 2)).squeeze(1)
        w = torch.bmm(writes[:, :-1].flip(1).float().contiguous(), maps.transpose(1, 2))
        v = w[right, lag - 1]
    else:
        # Transport once per distinct source, in the same order as kv-block-v1.
        z = torch.empty_like(h, dtype=torch.float32)
        v = torch.empty((len(coords), h.size(1)), device=device, dtype=torch.float32)
        for l in range(7):
            use = right == l
            selected, rev = torch.unique(lag[use], sorted=True, return_inverse=True)
            inputs = torch.cat([h[l : l + 1], writes[l, writes.size(1) - 1 - selected]])
            mapped = inputs.float() @ maps[l].T
            z[l] = mapped[0]
            v[use] = mapped[1:][rev]
    mixed = 0.5 * rms(z[left]) + 0.5 * rms(v)
    assert torch.isfinite(mixed).all()
    return mixed, z


@torch.no_grad()
def main(kind):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.device_count() == 1
    chosen = LAYERS[kind]
    eligible = model_layers(kind)
    assert set(chosen) <= set(eligible) and len(set(np.diff(chosen))) == 1
    cases = json.loads((ROOT / f"readout-ablation-v2/{kind}.json").read_text())
    assert len(cases) == (329 if kind == "qwen" else 227)
    print("PREFLIGHT", kind, torch.cuda.get_device_name(), chosen, len(cases), SIG)
    scoring.CHUNK = 100
    live = None
    if kind == "qwen":
        model, bank, mask = scoring.params()
        maps = bank[chosen]
        del bank
    else:
        live = Run(kind)
        model, mask = live.model, live.mask
        maps = torch.stack([live.maps[j] for j in chosen])
    folder = ROOT / "results" / HERE.name / kind
    folder.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    for i, case in enumerate(cases):
        path = folder / f"{i:03d}.npz"
        if path.exists():
            with np.load(path) as z:
                assert str(z["signature"]) == SIG and int(z["index"]) == i
            continue
        coords, inverse = draw(kind, case["length"], i)
        ids, labels, h, writes = get_states(kind, live, i, case, chosen)
        vectors, singles = mix(kind, h, writes, maps, coords)
        decoded = scoring.decode(model, mask, vectors, labels)
        # Separate diagnostic baseline. No singletons enter the pair search.
        single_ranks = scoring.decode(model, mask, singles, labels)["ranks"]
        ranks = decoded["ranks"]
        assert (
            ranks.shape == (min(BUDGET, 49 * (len(ids) - 1)), len(labels))
            and ranks.min() >= 1
        )
        scoring.commit(
            path,
            signature=SIG,
            index=i,
            task=case["task"],
            item=case["item"],
            ids=ids,
            targets=list(labels),
            layers=chosen,
            coords=coords,
            inverse=inverse,
            ranks=ranks,
            top10=decoded["top10"],
            single_ranks=single_ranks,
        )
        if i < 2 or (i + 1) % 25 == 0 or i + 1 == len(cases):
            print(
                "SAVED",
                i + 1,
                "/",
                len(cases),
                "unique",
                len(coords),
                "seconds",
                round(time.monotonic() - start, 1),
            )
    print("COMPLETE", kind)


if __name__ == "__main__":
    main(sys.argv[1])
