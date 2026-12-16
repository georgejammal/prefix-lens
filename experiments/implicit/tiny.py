import torch
from engine import Engine, from_hf, PrefixInteraction
from workspace_lens.tests.tiny_gemma_olmo import (
    build_tiny_gemma4_multimodal,
    build_tiny_olmo3,
)


def fixture(g):
    hf = (build_tiny_gemma4_multimodal if g else build_tiny_olmo3)()
    m = from_hf(hf, tokenizer=None, force_bos=False)
    e = Engine.__new__(Engine)
    e.m = m
    e.kind = "gemma" if g else "olmo"
    e.device = torch.device("cpu")
    e.n = 2
    e.maps = {j: torch.eye(m.d_model) for j in range(e.n)}
    e.configure([(0, 0), (1, 1)])
    e.interaction = PrefixInteraction(m.d_model)
    e.masks = {"general": torch.tensor([0])}
    e.exclude = {0}
    e.format = torch.tensor([0])
    return e


if __name__ == "__main__":
    for g in [True, False]:
        e = fixture(g)
        a, b = e.readout([1, 2, 3, 4], retain=True)
        print(e.kind, a[0].shape, e.cos)
        if g:
            e.extract([1, 2, 3, 4], select=True)
