"""Verify the optional FP32-only accelerator against the pinned L40S JVP and Hessian."""

import argparse
import json
from pathlib import Path
import torch
from hlens.graph import TransportGraph
from workspace_lens import get_hf_model

p = argparse.ArgumentParser()
p.add_argument("label")
a = p.parse_args()
root = Path("..").resolve()
dest = root / "results/V0/backend"
dest.mkdir(exist_ok=True, parents=True)
model = get_hf_model("Qwen/Qwen3-1.7B", attn_implementation="eager")
model._hf_model.float().eval().requires_grad_(False)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
docs = json.loads((root / "artifacts/prompts.json").read_text())
vals = {}
for layer in (3, 14, 24):
    for i, slot in [(0, 21), (1, 41)]:
        ids = model.encode(docs[i], max_length=64)
        g = TransportGraph(model, ids, layer)
        h = g.base[0, slot]
        v = torch.randn(
            h.numel(), generator=torch.Generator().manual_seed(256 + i + layer)
        ).to(h)
        v = v / v.norm() * h.norm()
        for mode in ("none", "rlens"):
            f = g.derivatives(slot, mode)
            for op in ("jvp", "d2"):
                z = getattr(f, op)(h, v)
                if not torch.isfinite(z).all():
                    raise RuntimeError("nonfinite backend guard")
                vals[f"{layer}_{i}_{mode}_{op}"] = z.cpu()
ref = root / "artifacts" / ("backend-" + a.label + ".pt")
torch.save(vals, ref)
notes = dict(
    model="Qwen/Qwen3-1.7B",
    gpu=torch.cuda.get_device_name(),
    torch=str(torch.__version__),
    vectors=len(vals),
    dtype="fp32",
)
if a.label != "l40s":
    reference = torch.load(root / "artifacts/backend-l40s.pt", weights_only=True)
    errors = {
        k: float((v - reference[k]).norm() / reference[k].norm().clamp_min(1e-12))
        for k, v in vals.items()
    }
    notes.update(
        relative_errors=errors,
        maximum=max(errors.values()),
        passed=max(errors.values()) < 0.005,
    )
    (dest / (a.label + ".json")).write_text(json.dumps(notes, indent=2))
    if not notes["passed"]:
        raise RuntimeError("FP32 backend agreement check failed")
    (dest / (a.label + "-passed")).write_text("pass\n")
else:
    (dest / (a.label + ".json")).write_text(json.dumps(notes, indent=2))
print(json.dumps(notes), flush=True)
