"""Frozen signed filters with a single shared lexical cue. No J++ weights loaded.
Compare trained and initial filters with identical list selection and ranking rules.
"""

import sys, time
import numpy as np
import torch
from filters import forward_vectors
from heldout import networks, read
from learn import raw_decoder, get_sample
from source_data import OUT, COUNT, freeze, commit
from lexical import vocab, standard
from centroid import context
from proposals import select
from surface import ranked, retrieve


@torch.inference_mode()
def main(m, stage):
    folder = OUT / m / stage
    # The prior is fixed to the Logit Lens winner on the fitting set.
    rule = read(m, "centroid", "frozen")["logit"]["prefix"]["winner"]
    settings = read(m, "core", "frozen")["learned"]
    plan = dict(
        filters=settings, rule=rule, selection="greedy_token_coverage", max_hidden=199
    )
    sig = freeze(folder / "frozen.json", plan)
    nets = networks(m, settings)
    decoder = raw_decoder(m)
    W, gain, mask = decoder
    geometry = vocab(m, decoder)
    with np.load(OUT / m / "centroid/groups.npz") as a:
        groups = a["groups"]
        df = torch.from_numpy(a["df"]).cuda()
    print("LOCKED", sig, rule, flush=True)
    started = time.time()
    for i in range(COUNT[m]):
        path = folder / "test" / f"{i:03d}.npz"
        if path.is_file():
            with np.load(path) as a:
                assert str(a["signature"]) == sig
            continue
        x, e, r = get_sample(m, i, False)
        ids = torch.as_tensor(r["ids"], device=W.device)
        signal = context(geometry, ids, mask, e, df, None, {rule["signal"]})[
            rule["signal"]
        ]
        archive = dict(
            index=i, task=r["task"], item=r["item"], tokens=r["ids"], signature=sig
        )
        for name, net in nets.items():
            v, pos, w = forward_vectors(x, e, net)
            s = (v * gain) @ W.T
            assert 7 < len(s) <= 199
            # Compute only one set of vocabulary projections. The single cue
            # is reused for every mixture. Record raw and adjusted lists separately.
            raw = ranked(s, mask)
            n = min(len(s), 100)
            take = select(raw[:, :10], limit=n)
            chosen = take[np.arange(100) % n]
            amount = rule["amount"]
            j = torch.arange(7, 100, device=s.device)
            if rule["profile"] == "vary":
                amount = amount * (0.2 + 1.6 * ((j * 0.61803398875) % 1.0))[:, None]
            elif rule["profile"] == "split":
                amount = amount * torch.where(j % 3 == 0, 0.0, 1.25)[:, None]
            reranked = ranked(
                standard(s)[
                    torch.as_tensor(chosen[7:], device=s.device, dtype=torch.long)
                ]
                + amount * signal,
                mask,
            )
            bank = np.concatenate([raw[:7], reranked])
            pref = name + "__"
            archive[pref + "count"] = len(s)
            archive[pref + "selection"] = chosen
            archive[pref + "locations"] = pos.cpu().numpy()
            archive[pref + "plain"] = raw[take, :10]
            archive[pref + "word"] = retrieve(raw[chosen], groups)
            archive[pref + "context"] = bank[:, :10]
            archive[pref + "context_word"] = retrieve(bank, groups)
        commit(path, archive)
        if i % 40 == 0:
            print("test", i, round(time.time() - started, 1), flush=True)
    commit(
        folder / "complete.json",
        dict(
            signature=sig,
            count=COUNT[m],
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
        ),
    )
    print("DONE", m, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
