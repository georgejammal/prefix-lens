"""Compare diagnostic access to the intermediate with causal effects on the answer."""

from paths import DIR, CACHE
from common import read, STORE, OUT, save
from screen import load_maps
import torch, json


@torch.no_grad()
def probe(m, meta):
    dest = DIR / "readout.json"
    if dest.exists():
        return
    maps = load_maps("olmo")
    base = json.loads((OUT / "olmo" / "manifest.json").read_text())
    mask = base["mask"]
    r = {}
    for name, c in meta["prompts"].items():
        x = read(CACHE / (name + ".pt"))
        hs = x["state"][:31, [c["stop"] - 1, -1]].float().cuda()
        d = {}
        for key, v in [("native", hs), ("jpp", hs @ maps.transpose(1, 2))]:
            logits = m.unembed(v.flatten(0, 1))
            logits[:, mask] = -torch.inf
            brief = {}
            for field in ("concept", "swap", "answer", "alt"):
                peak = logits[:, c[field + "_ids"]].amax(-1)
                rank = 1 + (logits > peak[:, None]).sum(-1)
                brief[field] = rank.view(31, 2).cpu().tolist()
            d[key] = brief
        r[name] = d
    save(dest, r)
    print("READOUT COMPLETE")
