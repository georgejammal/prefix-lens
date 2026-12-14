"""Recompute 8 WikiText clusters per eligible OLMo block with the J++ procedure."""

import time, json, gc, hashlib
from contextlib import ExitStack
import torch
from common import ROOT, save
from paths import initialize
from workspace_lens.routing.router import ActivationRouterCollection
from workspace_lens.utils import get_position_mask_with_early_skips

DEST = ROOT / "results" / "concept-routing-v1"
SHA = "8dc1795b2656e4a25f868ab48ba7ba3c71d51f8f616280448440813e88797ac3"


def gather(m, prompts, N=31, bs=8):
    # Only right padding is used. The causal mask keeps padded keys outside every retained query.
    rows = m.tokenizer(
        prompts, max_length=128, truncation=True, add_special_tokens=True
    ).input_ids
    assert all(
        m.encode(prompts[i], max_length=128)[0].tolist() == rows[i]
        for i in [0, 1, len(rows) - 1]
    )
    rows = [r for r in rows if len(r) > 17]
    sizes = [int(get_position_mask_with_early_skips(len(a), 16).sum()) for a in rows]
    assert all(n == len(a) - 17 for n, a in zip(sizes, rows))
    n = sum(sizes)
    # Store at model precision and stage one layer at a time for FP32 PCA.
    store = torch.empty(N, n, m.d_model, dtype=torch.bfloat16, device="cpu")
    print("POSITIONS", len(rows), n, "HOST GB", store.numel() * 2 / 1e9)
    at = 0
    tic = time.monotonic()
    with ExitStack() as stack:
        activations = {}
        for j, b in enumerate(m.layers[:N]):

            def put(module, inputs, outputs, idx=j):
                activations[idx] = outputs

            stack.callback(b.register_forward_hook(put).remove)
        for step in range(0, len(rows), bs):
            batch = rows[step : step + bs]
            ids = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(a) for a in batch], batch_first=True, padding_value=0
            ).to(m.input_device)
            take = torch.cat(
                [
                    torch.arange(16, len(a) - 1) + i * ids.shape[1]
                    for i, a in enumerate(batch)
                ]
            ).to(m.input_device)
            m.forward(ids)
            packed = torch.stack(
                [activations[i].flatten(0, 1).index_select(0, take) for i in range(N)]
            )
            assert (
                packed.shape == (N, len(take), m.d_model)
                and torch.isfinite(packed).all()
            )
            store[:, at : at + len(take)].copy_(packed.cpu())
            activations.clear()
            at += len(take)
            del packed
            if step % 160 == 0:
                print("COLLECT", step, len(rows), at, round(time.monotonic() - tic, 2))
    assert at == n
    return store, len(rows)


@torch.no_grad()
def main():
    data = (ROOT / "artifacts/prompts.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == SHA
    prompts = json.loads(data)
    assert len(prompts) == 1000
    m = initialize()
    bank, n = gather(m, prompts)
    del m
    gc.collect()
    torch.cuda.empty_cache()
    router = ActivationRouterCollection(num_clusters=8, projection_dim=64, seed=0)
    print("FIT PCA AND KMEANS")
    info = []
    for i, layer in enumerate(bank):
        points = layer.cuda()
        router.fit({i: points})
        fit = router.layer_routers_L_dict[i]
        counts = torch.bincount(fit.assign(points), minlength=8)
        assert counts.min() > 0 and counts.sum() == len(points)
        info.append(counts.tolist())
        print("LAYER", i, counts.tolist())
        del points
    tmp = DEST / "router.temp"
    router.save(str(tmp))
    tmp.replace(DEST / "router.pt")
    save(
        DEST / "wiki.json",
        dict(
            sha=SHA,
            positions=bank.shape[1],
            documents=n,
            counts=info,
            num_clusters=8,
            dimensions=64,
        ),
    )
    print("COMPLETE", torch.cuda.max_memory_allocated() / 1e9)


if __name__ == "__main__":
    main()
