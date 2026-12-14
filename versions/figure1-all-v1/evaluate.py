"""Current-token lens comparisons. Score every layer once, then subset offline."""

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
import run as qwen
from experiment import Run, ROOT, REVS, NAMES
from reader import Capture
from jpp_eval import native_logits, target_ranks
from workspace_lens.utils import load_lens_file

HERE = Path(__file__).resolve().parent
OUT = ROOT / "results" / HERE.name
STORE = qwen.STORE
SIG = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


# Score the five baseline families at seven and all eligible layers with the same frozen
# cohort per model.


def tuned(kind, n, anchors):
    model = NAMES[kind].split("/")[-1]
    folder = (
        ROOT / "artifacts/depth-grid"
        if kind == "qwen"
        else STORE / "olmo-depth-hessian-v1"
    )
    saved = torch.load(
        ROOT / "artifacts" / model / "tuned.pt", map_location="cpu", weights_only=True
    )
    for l in range(n):
        state = (
            saved[l]
            if l in anchors
            else torch.load(
                folder / f"tuned-{l:02d}.pt", map_location="cpu", weights_only=True
            )["state"]
        )
        yield state["weight"].cuda().float(), state["bias"].cuda().float()


def mapped(kind, arm, x, anchors):
    n = x.size(1)
    if arm == "Logit":
        return x
    if arm == "Tuned":
        z = torch.empty_like(x)
        for l, (weight, bias) in enumerate(tuned(kind, n, anchors)):
            z[:, l] = x[:, l] + torch.nn.functional.linear(x[:, l], weight, bias)
        return z
    folder = STORE / "jr-kv-v1"
    if kind == "qwen":
        folder = folder / "local-slices"
    lens = load_lens_file(
        str(folder / kind / arm / "lens.pt"), hf_model_name=NAMES[kind]
    )
    assert lens.config.lrp_mode == {"J": "none", "R": "rlens"}[arm]
    maps = lens.jacobians_L_dict_FN
    assert sorted(maps) == list(range(n))
    z = torch.empty_like(x)
    for l in range(n):
        z[:, l] = x[:, l] @ maps[l].cuda().float().T
    return z


@torch.no_grad()
def main(kind):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.device_count() == 1
    print("START", kind, torch.cuda.get_device_name(), SIG)
    n = {"qwen": 63, "olmo": 31}[kind]
    anchors = [(n + 1) * j // 8 for j in range(1, 8)]
    cases = json.loads((ROOT / f"readout-ablation-v2/{kind}.json").read_text())
    assert len(cases) == (329 if kind == "qwen" else 227)
    folder = OUT / kind
    folder.mkdir(parents=True, exist_ok=True)
    if kind == "qwen":
        model, jpp, mask = qwen.params()
    else:
        live = Run(kind)
        model, jpp, mask = live.model, live.maps, live.mask
    print("HEAD", model._lm_head.weight.shape, "MASK", len(mask), "ANCHORS", anchors)
    states = []
    targets = []
    token_ids = []
    for i, c in enumerate(cases):
        raw = torch.load(
            STORE / "readout-ablation-v2" / kind / f"{i:03d}.pt",
            weights_only=True,
            map_location="cpu",
            mmap=True,
        )
        assert raw["revision"] == REVS[kind] and all(
            raw[k] == c[k] for k in ("task", "item", "index")
        )
        assert raw["layers"] == list(range(n)) and len(raw["ids"]) == c["length"]
        targets.append(raw["labels"])
        token_ids.append(raw["ids"])
        if kind == "qwen":
            # Same cached current-token states as the 1,000-pair Prefix Lens run.
            h = raw["current"].cuda().float()
        else:
            # Match OLMo's live-cache readout on the prefix, then its final token.
            ids = torch.tensor([raw["ids"]], device=live.model.input_device)
            cache = live.forward(ids[:, :-1]).past_key_values
            with Capture(model, range(n), []).hooks() as cap:
                live.forward(ids[:, -1:], cache)
            h = torch.cat([cap.states[l] for l in range(n)]).float()
        assert h.size() == (n, model._lm_head.weight.shape[1])
        states.append(h)
        if i % 50 == 0:
            print("STATES", i + 1)
    x = torch.stack(states)
    del states
    assert torch.isfinite(x).all()
    meta = dict(
        signature=SIG,
        revision=REVS[kind],
        layers=list(range(n)),
        anchors=anchors,
        mask=sorted(mask.tolist()),
        cases=cases,
        ids=token_ids,
        targets=targets,
    )
    qwen.atomic_json(folder / "cohort.json", meta)
    for arm in ("Jpp", "Logit", "Tuned", "J", "R"):
        dest = folder / f"{arm}.npz"
        if dest.exists():
            with np.load(dest) as f:
                assert str(f["signature"]) == SIG
            continue
        print("SCORING", arm)
        if arm == "Jpp":
            z = torch.stack([x[:, l] @ jpp[l].T for l in range(n)], dim=1)
        else:
            z = mapped(kind, arm, x, anchors)
        assert z.shape == x.shape and torch.isfinite(z).all()
        ranks = []
        for i, row in enumerate(z):
            logits = native_logits(model, row.contiguous(), mask)
            ranks.append(
                torch.stack(
                    [target_ranks(logits, forms) for forms in targets[i].values()]
                )
            )
        mat = torch.cat(ranks).cpu().int().numpy()
        assert mat.shape == ((526 if kind == "qwen" else 286), n) and mat.min() >= 1
        qwen.commit(dest, signature=SIG, ranks=mat, anchors=anchors)
        print(
            "SAVED",
            arm,
            mat.shape,
            "hits",
            int((mat[:, anchors].min(1) <= 10).sum()),
            int((mat.min(1) <= 10).sum()),
            "peak_GB",
            torch.cuda.max_memory_allocated() / 1e9,
        )
        del z
    print("COMPLETE", kind)


if __name__ == "__main__":
    main(sys.argv[1])
