"""Freeze prompt-only choices, then decode exactly one list per item and method."""

import hashlib
import json

import torch
from depth_common import ROOT, make_decoder
from huggingface_hub import hf_hub_download
from select_positions import select
from workspace_lens.utils import load_lens_file

RUN = ROOT / "prompt-selected-run"
RESULTS = ROOT / "results/prompt-selected-v1"
FRESH = ROOT / "artifacts/prompt-selected-v1"
MODEL = "Qwen/Qwen3.6-27B"
LENS_REV = "237dab6ea0e611d964bf407f13ba1655f1a6ae43"


# Learn which positions to pool into a single answer list using calibration prompts and
# transfer controls.


def inputs(visible, digest):
    sources = []
    uids = []
    cache_map = json.loads((RUN / "cache-index.json").read_text())["released"]
    ids_for_key = {tuple(key): uid for uid, key in cache_map.items()}
    for path in sorted((ROOT / "artifacts/depth-grid").glob("eval-*.pt")):
        # Read the state tensor and the cache row index only.
        obj = torch.load(path, map_location="cpu", weights_only=True)
        sources.append(torch.stack([obj["residuals_L_dict_PN"][l] for l in range(63)]))
        uids.extend(ids_for_key[tuple(k)] for k in obj["header"]["item_keys"])
    assert len(uids) == len(set(uids)) == 329
    assert (FRESH / "capture.done").read_text() == digest
    for path in sorted(FRESH.glob("fresh-*.pt")):
        obj = torch.load(path, map_location="cpu", weights_only=True)
        assert obj["digest"] == digest
        sources.append(obj["h"])
        uids.extend(obj["uids"])
    assert len(uids) == len(set(uids)) == 389 and set(uids) == {
        r["uid"] for k in ("released", "fresh") for r in visible[k]
    }
    return torch.cat(sources, dim=1), uids


@torch.inference_mode()
def predict():
    assert (RESULTS / "fit.done").exists()
    selection_path = RESULTS / "choices.json"
    select(RUN, RESULTS, selection_path.with_suffix(".tmp"))
    selection_path.with_suffix(".tmp").replace(selection_path)
    selection = json.loads(selection_path.read_text())
    visible = (RUN / "visible-prompts.json").read_bytes()
    digest = hashlib.sha256(visible).hexdigest()
    assert selection["visible_sha256"] == digest
    states, uids = inputs(json.loads(visible), digest)
    choices = selection["choices"]
    assert set(choices) == set(uids)
    methods = sorted(choices[uids[0]])
    lens_path = hf_hub_download(
        "koayon/jpp-lenses",
        "qwen3.6-27b/lens.pt",
        revision=LENS_REV,
        local_files_only=True,
    )
    lens = load_lens_file(lens_path, hf_model_name=MODEL)
    assert sorted(lens.source_layers) == list(range(63))
    required = {l: set() for l in range(63)}
    for i, uid in enumerate(uids):
        for a, b, num in choices[uid].values():
            assert (a == b and num == 0) or (b - a >= 2 and 1 <= num <= 10)
            required[a].add(i)
            required[b].add(i)
    vectors = {}
    for l, indices in required.items():
        if indices:
            index = sorted(indices)
            h = lens.transport(states[l, index].float().cuda(), l)
            vectors.update({(l, i): v for i, v in zip(index, h)})
    del lens, states
    decode, spec = make_decoder()
    excluded = torch.tensor(spec["excluded"], device="cuda")
    predictions = {uid: {} for uid in uids}
    for method in methods:
        h = []
        for i, uid in enumerate(uids):
            a, b, num = choices[uid][method]
            left = vectors[a, i]
            h.append(left if a == b else torch.lerp(left, vectors[b, i], num / 11))
        for start, batch in enumerate(torch.stack(h).split(24)):
            scores = decode(batch)
            assert torch.isfinite(scores).all()
            scores.index_fill_(-1, excluded, -torch.inf)
            ranked = scores.argsort(dim=-1, descending=True, stable=True)[
                :, :20
            ].tolist()
            for uid, words in zip(uids[start * 24 :], ranked):
                assert len(set(words)) == 20
                predictions[uid][method] = words
    assert all(set(v) == set(methods) for v in predictions.values())
    report = {
        "model": MODEL,
        "lens_revision": LENS_REV,
        "visible_sha256": digest,
        "selection_sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
        "top20": predictions,
    }
    path = RESULTS / "predictions.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, sort_keys=True))
    tmp.replace(path)
    print(
        "Predictions committed",
        len(predictions),
        "items,",
        len(methods),
        "methods,",
        hashlib.sha256(path.read_bytes()).hexdigest(),
        flush=True,
    )


if __name__ == "__main__":
    predict()
