"""Fit missing affine Tuned Lens maps with the original seven-layer recipe."""

import os
import torch
from torch import nn
from torch.nn import functional as F
from od_common import DATA as BANK, LAYERS, PAPER, decoder as make_decoder


def main():
    assert (BANK / "metadata.json").is_file()
    device = "cuda"
    decode, _ = make_decoder()
    banks = [
        torch.load(p, mmap=True, weights_only=True, map_location="cpu")
        for p in sorted(BANK.glob("wiki-*.pt"))
    ]
    assert len(banks) == 9

    def data(layer):
        return torch.cat([b[layer] for b in banks[:8]]).cuda(), banks[8][layer].cuda()

    train_final, val_final = data(31)
    assert len(train_final) == sum(len(b[31]) for b in banks[:8])
    # Same BF16 teacher logits produced by the frozen head, shared by every translator.
    with torch.no_grad():
        teacher = torch.cat([decode(h) for h in train_final.split(96)])
        val_teacher = torch.cat([decode(h) for h in val_final.split(96)])
    del train_final, val_final
    shard = int(os.environ["SLURM_ARRAY_TASK_ID"])
    shards = int(os.environ["SLURM_ARRAY_TASK_COUNT"])
    for l in [l for l in LAYERS if l not in PAPER][shard::shards]:
        path = BANK / f"tuned-{l:02d}.pt"
        if path.exists():
            continue
        h, v = data(l)
        translator = nn.Linear(h.shape[-1], h.shape[-1], device=device)
        nn.init.zeros_(translator.weight)
        nn.init.zeros_(translator.bias)
        opt = torch.optim.AdamW(translator.parameters(), lr=1e-4, weight_decay=0)

        def loss(batch, target):
            x = batch.float()
            student = decode(x + translator(x)).float().log_softmax(-1)
            return F.kl_div(
                student,
                target.float().log_softmax(-1),
                reduction="batchmean",
                log_target=True,
            )

        generator = torch.Generator().manual_seed(0)
        best = float("inf")
        history = []
        for epoch in range(5):
            if epoch:
                for idx in torch.randperm(len(h), generator=generator).split(96):
                    opt.zero_grad(set_to_none=True)
                    loss(h[idx], teacher[idx]).backward()
                    nn.utils.clip_grad_norm_(translator.parameters(), 1.0)
                    opt.step()
            with torch.no_grad():
                kl = sum(
                    float(loss(x, y)) * len(x)
                    for x, y in zip(v.split(96), val_teacher.split(96))
                ) / len(v)
            history.append(kl)
            if kl < best:
                best = kl
                state = {
                    k: t.detach().cpu().clone()
                    for k, t in translator.state_dict().items()
                }
        assert best < float("inf") and history[0] > 0
        temp = path.with_suffix(".tmp")
        torch.save(
            {"state": state, "validation": history, "best_epoch": history.index(best)},
            temp,
        )
        temp.replace(path)
        print("Tuned layer", l, "KL", best, flush=True)


if __name__ == "__main__":
    main()
