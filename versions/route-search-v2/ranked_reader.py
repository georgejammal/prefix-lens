"""Portable inference for the learned ranker. Only local dependencies are
prefix_reader.py and evidence.py. No fitting code runs during inference.

Use ranker/frozen.json for the matching model and choose "jpp" or "logit".
The input embedding geometry uses BF16, and output geometry uses float32.
All decoder weights, states and attention tensors should share a device.
"""

from functools import lru_cache
import numpy as np
import torch
from prefix_reader import states, rms, standard, decode, lexicon
from evidence import assemble, dictionary, predict, surface_features


@lru_cache(maxsize=128)
def anchors(T, L):
    """Cover the earlier-token by depth rectangle in 76 deterministic steps."""
    assert 3 <= T <= 50 and L >= 24
    y, d = np.mgrid[1 : T - 1, round(0.15 * (L - 1)) : round(0.94 * (L - 1))]
    xy = np.stack(
        [
            ((T - 2 - y.ravel()) / max(T - 3, 1)) ** 0.5,
            (d.ravel() - d.min()) / max(1, d.max() - d.min()),
        ],
        1,
    )
    j = int(np.square(xy - [0.3, 0.6]).sum(1).argmin())
    dist = np.full(len(xy), np.inf)
    slots = []
    for _ in range(min(76, len(xy))):
        slots.append(int(y.flat[j] * L + d.flat[j]))
        dist = np.minimum(dist, np.square(xy - xy[j]).sum(1))
        j = int(dist.argmax())
    return (slots * 76)[:76]


def native_bank(z, block_ids, attention):
    T, L, D = z.shape
    ids = lambda a: torch.as_tensor(a, device=z.device, dtype=torch.long)
    chosen = [round((L + 1) * i / 8) for i in range(1, 8)]
    while len(chosen) < 24:
        j = max(range(L), key=lambda i: (min(abs(i - k) for k in chosen), -i))
        chosen.append(j)
    seed = ids(chosen)
    grid = ids(anchors(T, L))
    token = grid // L
    layer = grid % L
    depth = ids(block_ids) - 1
    att = attention.float().mean(1)
    logmass = att[:, token].T.clamp_min(1e-20).log()
    share = z.new_tensor([0.0, 0.3, 0.5, 0.7])[torch.arange(76, device=z.device) % 4]
    allowed = depth[None] > layer[:, None]
    assert allowed.any(1).all()
    w = logmass.masked_fill(~allowed, -torch.inf).softmax(-1)
    source = z[token, layer]
    tail = rms(torch.lerp(source, w @ z[-1, depth], share[:, None]))
    first = torch.stack([seed * 0, seed * 0 + T - 1, seed, seed, seed * 0], 1).float()
    trace = torch.stack(
        [1 + (share > 0).long(), token, layer, depth[w.argmax(1)], share], 1
    )
    return torch.cat([z[-1, seed], tail]), torch.cat([first, trace])


def prepare(input_table, head, tokenizer):
    """Tokenizers-library tokenizer, once per model. Cache or persist the returned data."""
    n = tokenizer.get_vocab_size()
    text = (
        tokenizer.decode([j], skip_special_tokens=False) if j < n else ""
        for j in range(len(head))
    )
    return (lexicon(input_table.bfloat16()), lexicon(head.float())), dictionary(text)


def context(ids, mask, writes, voc, words):
    allowed = ~torch.isin(ids, mask)
    if not allowed.any():
        allowed.fill_(True)
    m = writes.float()
    m = (m / m.sum(1, keepdim=True).clamp_min(1e-8)).mean(0)[allowed].sqrt()
    m /= m.sum().clamp_min(1e-8)
    features = []
    for table, mean, norm in voc:
        unit = torch.nn.functional.normalize(table[ids].float() - mean, dim=1)
        sim = ((unit.to(table.dtype) @ table.T).float() - (unit @ mean)[:, None]) / norm
        sim.scatter_(1, ids[:, None], 0.0)
        a = standard(sim).clamp(-5, 12)[allowed]
        features.extend([a.mean(0), a.amax(0), a[-1], m @ a])
    shape = surface_features(words, ids.cpu().numpy(), allowed.cpu().numpy())
    return torch.cat(
        [torch.stack(features, 1), torch.as_tensor(shape, device=ids.device)], 1
    )


@torch.inference_mode()
def read_ranked(
    h,
    W,
    gain,
    mask,
    block_ids,
    attention,
    writes,
    ids,
    prepared,
    settings,
    *,
    maps=None,
    rule="form_word",
):
    """Generate a single target-independent collection of 100 ten-token lists.
    W is the native output matrix. writes is the [blocks,T] norm returned
    by cached_row. Pass the effective final RMS gain, including any unit offset.
    The 50-token upper bound prevents violating the 200-projection cap.
    """
    assert len(ids) == h.shape[1] and 3 <= len(ids) <= 50
    voc, words = prepared
    v, tr = native_bank(states(h, maps), block_ids, attention)
    scores = (v * gain) @ W.T
    normed = standard(scores)
    x = assemble(
        normed, tr, [voc[1][2], voc[0][2]], context(ids, mask, writes, voc, words)
    )
    choice = settings["settings"][rule]
    offset = predict(x, settings["models"][choice["family"]])
    assert choice["scale"] is not None
    adjusted = normed[7:] + choice["scale"] * offset[None]
    result = decode(
        scores[:7], adjusted, mask, words[0] if rule.endswith("word") else None
    )
    return result, tr, 100 + 2 * len(ids)


def surface_bias(features, model, policy):
    """Transparent decomposition into word shape, literal repetition and shared affixes."""
    from evidence import BASE, SHAPE

    size = len(BASE)
    assert model["columns"][size:] == SHAPE
    t = lambda k: features.new_tensor(model[k][size:])
    impact = ((features - t("center")) / t("scale")).clamp(-7, 7) * t("coefs")
    return policy["weight"] * (impact[:, :8].sum(1) + impact[:, 8]), policy[
        "affix"
    ] * impact[:, 9:].sum(1)


@torch.inference_mode()
def read_lookback(
    h,
    W,
    gain,
    mask,
    block_ids,
    attention,
    writes,
    ids,
    prepared,
    settings,
    *,
    maps=None,
    route="time",
    spelling=True,
    temperature=0.0,
):
    """Reproduce the simple same-layer lookback, optionally with fitted affix scores.
    Use the appropriate entry from blend/frozen.json. The default temperature
    leaves each spelling represented by its maximum-scoring token variant.
    """
    from prefix_reader import routes, lexical_scores

    assert len(ids) == h.shape[1]
    voc, words = prepared
    first, branches, trace, mass = routes(states(h, maps), block_ids, attention, writes)
    c = settings["context"]
    cue = lexical_scores(voc[int(c["table"] == "output")], ids, mask, mass, c["mode"])
    scores = (torch.cat([first, branches[route]]) * gain) @ W.T
    revised = standard(scores[7:]) + c["strength"] * cue
    if spelling:
        eligible = (~torch.isin(ids, mask)).cpu().numpy()
        shape = surface_features(words, ids.cpu().numpy(), eligible)
        typ, affix = surface_bias(
            torch.as_tensor(shape, device=W.device),
            settings["model"],
            settings["policies"]["full"],
        )
        revised = revised + typ + affix
    if temperature:
        from word_mass import pool

        revised = pool(
            revised,
            torch.as_tensor(words[0], device=W.device, dtype=torch.long),
            mask,
            temperature,
        )
    return decode(scores[:7], revised, mask, words[0]), trace, 100 + len(cue)
