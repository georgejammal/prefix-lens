"""Keep the live experiment code and change only the Qwen device map for 24 GiB cards."""

import torch, longrun, experiment
from pathlib import Path
import inspect


# Reuse the same model, lens, precision, KV capture, staged transfers and sampling.
# Split 24/27/13 blocks, leaving more room on card 2 for the matrices and head.
def setup():
    code = inspect.getsource(experiment.Run)
    start = code.index("            assert torch.cuda.device_count() == 2")
    end = code.index('        print("LOADING"', start)
    code = (
        code[:start]
        + """            assert torch.cuda.device_count() == 3
            placement={"model.embed_tokens":0, "model.rotary_emb":0,
                       "model.norm":2, "lm_head":2}
            placement.update({f"model.layers.{i}":int(i>=24)+int(i>=51) for i in range(64)})
"""
        + code[end:]
    )
    ns = dict(vars(experiment))
    exec(compile(code, "<three-card placement>", "exec"), ns)
    longrun.p.Run = ns["Run"]


if __name__ == "__main__":
    setup()
    longrun.main("qwen")
