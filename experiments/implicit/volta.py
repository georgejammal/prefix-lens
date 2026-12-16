"""Reference fallback for compute capability 7.0.
Preserve BF16 weights and rounding at operator boundaries. Accumulate unsupported
operations in FP32. Keep all scores in a separate tree for a paired hardware check.
"""

import os
import torch
import torch.nn.functional as F
from functools import wraps
from pathlib import Path


def tiled_linear(linear, x, weight, bias=None, tile=8192):
    chunks = []
    values = x.float()
    for first in range(0, len(weight), tile):
        w = weight[first : first + tile].float()
        b = None if bias is None else bias[first : first + tile].float()
        chunks.append(linear(values, w, b).to(x.dtype))
        del w
    return torch.cat(chunks, dim=-1)


def setup():
    assert torch.cuda.get_device_capability() == (7, 0)
    print(
        "VOLTA",
        torch.__version__,
        torch.cuda.get_device_name(),
        torch.cuda.get_device_properties(0).total_memory,
    )

    def up(x):
        return x.float() if torch.is_tensor(x) and x.dtype == torch.bfloat16 else x

    def wrap(f):
        @wraps(f)
        def apply(x, *args, **kwargs):
            if not torch.is_tensor(x) or x.dtype != torch.bfloat16:
                return f(x, *args, **kwargs)
            # Row tiles avoid expanding a multi-gigabyte vocabulary matrix
            # into one FP32 temporary on a 32 GB card. Each dot product still
            # sees the complete hidden dimension and is rounded once.
            if (
                f.__name__ == "linear"
                and args
                and args[0].ndim == 2
                and args[0].shape[0] > 65536
            ):
                bias = args[1] if len(args) > 1 else kwargs.get("bias")
                return tiled_linear(f, x, args[0], bias)
            out = f(
                up(x), *[up(t) for t in args], **{k: up(t) for k, t in kwargs.items()}
            )
            return out.to(torch.bfloat16)

        return apply

    for name in ["linear", "conv1d", "scaled_dot_product_attention"]:
        setattr(F, name, wrap(getattr(F, name)))
    orig = torch.einsum

    def einsum(eq, *xs, **kw):
        if (
            isinstance(eq, str)
            and xs
            and torch.is_tensor(xs[0])
            and xs[0].dtype == torch.bfloat16
        ):
            return orig(eq, *[up(v) for v in xs], **kw).bfloat16()
        return orig(eq, *xs, **kw)

    torch.einsum = einsum
    # Check exact boundary rounding for a small deterministic product.
    a = torch.randn((128, 128), device="cuda").bfloat16()
    assert torch.equal(F.linear(a, a), (a.float() @ a.float().T).bfloat16())


if __name__ == "__main__":
    import sys

    setup()
    assert os.environ["IP_OUT"].endswith("implicit-v1-volta")
    import suite

    kind = sys.argv[1]
    if (
        kind == "gemma"
        and not (Path(os.environ["IP_OUT"]) / "gemma" / "reader.safetensors").exists()
    ):
        import calibrate

        calibrate.run(evaluate=sys.argv[2:])
    else:
        suite.run()
