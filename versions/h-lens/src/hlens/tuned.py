"""A data-matched, per-layer affine Tuned Lens with a frozen teacher and decoder."""

import torch
from torch import nn
from hlens.device import gpu_transfer
from torch.nn import functional as F
from workspace_lens.utils import (
    get_position_mask_with_early_skips,
    record_activations,
    token_ids_sha256,
)


class TunedReadout:
    def __init__(self, translators):
        self.translators = translators
        self.source_layers = sorted(translators)

    def move_parameters_to_device(self, device):
        for translator in self.translators.values():
            translator.to(device)

    def transport(self, residual, layer):
        translator = self.translators[layer]
        x = gpu_transfer(residual, translator.weight.device).float()
        return x + translator(x)


def cache_positions(model, prompts, layers):
    bank = {layer: [] for layer in [*layers, model.n_layers - 1]}
    identities = []
    for text in prompts:
        ids, acts = record_activations(model, text, 128, list(bank))
        keep = get_position_mask_with_early_skips(ids.shape[1], 16)
        for layer in bank:
            bank[layer].append(acts[layer][keep].detach().cpu())
        identities.append(
            {"ids_sha256": token_ids_sha256(ids[0]), "kept": int(keep.sum())}
        )
    return {l: torch.cat(rows) for l, rows in bank.items()}, identities


def fit_tuned(model, layers, prompts, out, epochs=4, batch_size=96):
    """Select one epoch per layer by same-position forward KL on router prompts 65–72."""
    device = model.input_device
    train, identities = cache_positions(model, prompts[:64], layers)
    valid, _ = cache_positions(model, prompts[64:72], layers)
    final = model.n_layers - 1
    means = {layer: train[layer].float().mean(dim=0) for layer in layers}
    torch.save(means, out / "means.pt")
    thresholds = {
        l: float((train[l].float() - means[l]).norm(dim=1).quantile(0.9))
        for l in layers
    }
    torch.save(thresholds, out / "thresholds.pt")
    records, weights = [], {}
    for layer in layers:
        translator = nn.Linear(model.d_model, model.d_model, device=device)
        nn.init.zeros_(translator.weight)
        nn.init.zeros_(translator.bias)
        opt = torch.optim.AdamW(translator.parameters(), lr=1e-4, weight_decay=0)

        def loss(data, indices):
            with torch.no_grad():
                target = (
                    model.unembed(data[final][indices].to(device))
                    .float()
                    .log_softmax(-1)
                )
            h = data[layer][indices].to(device).float()
            student = model.unembed(h + translator(h)).float().log_softmax(-1)
            return F.kl_div(student, target, log_target=True, reduction="batchmean")

        best_loss = float("inf")
        rng = torch.Generator().manual_seed(0)
        for epoch in range(epochs + 1):
            if epoch:
                for idx in torch.randperm(len(train[layer]), generator=rng).split(
                    batch_size
                ):
                    opt.zero_grad(set_to_none=True)
                    loss(train, idx).backward()
                    torch.nn.utils.clip_grad_norm_(translator.parameters(), 1.0)
                    opt.step()
            with torch.no_grad():
                validation = sum(
                    float(loss(valid, idx)) * len(idx)
                    for idx in torch.arange(len(valid[layer])).split(batch_size)
                ) / len(valid[layer])
            records.append(
                {"layer": layer, "epoch": epoch, "validation_kl": validation}
            )
            if validation < best_loss:
                weights[layer] = {
                    k: v.detach().cpu().clone()
                    for k, v in translator.state_dict().items()
                }
                best_loss = validation
        print("Tuned Lens", layer, "validation KL", best_loss, flush=True)
    torch.save(weights, out / "tuned.pt")
    return {
        "epochs": epochs,
        "lr": 1e-4,
        "batch_size": batch_size,
        "optimizer": "AdamW",
        "epoch_selection": "per-layer minimum KL on WikiText pool entries 65–72",
        "fit_positions": identities,
        "validation": records,
    }


def load_tuned(path, device):
    translators = {}
    for layer, state in torch.load(
        path, map_location=device, weights_only=True
    ).items():
        d = state["weight"].shape[0]
        probe = nn.Linear(d, d, device=device)
        probe.load_state_dict(state)
        translators[layer] = probe.requires_grad_(False).eval()
    return TunedReadout(translators)
