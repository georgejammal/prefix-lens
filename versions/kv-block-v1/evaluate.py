"""Matched 1,000-pair J++ comparison. No training or target-directed sampling."""

import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig

from core import ARMS, pairs, readouts
from reader import Capture
from experiment import Run, REVS, ROOT
import run as scoring

HERE = Path(__file__).resolve().parent
OUT = ROOT / "results" / HERE.name


def load_pt(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def fingerprint(kind):
    files = [
        HERE / "core.py",
        Path(__file__),
        ROOT / "live-kv-v1/reader.py",
        ROOT / "live-kv-v1/experiment.py",
        ROOT / "qwen-sweep-v3/run.py",
        ROOT / "qwen-sweep-v3/jpp_eval.py",
        ROOT / "readout-ablation-v2" / f"{kind}.json",
    ]
    return hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()


class Qwen:
    """Use the exact saved states and gated attention writes of the old paired run."""

    def __init__(self):
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5MLP,
            Qwen3_5RMSNorm,
        )

        self.model, self.maps, self.mask = scoring.params()
        print("QWEN DECODER AND J++ READY")
        folder = ROOT / "hf/hub/models--Qwen--Qwen3.6-27B/snapshots" / REVS["qwen"]
        cfg = AutoConfig.from_pretrained(str(folder), local_files_only=True).text_config
        weights = json.loads((folder / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.blocks = [
            i for i, t in enumerate(cfg.layer_types[:-1]) if t == "full_attention"
        ]
        assert len(self.blocks) == 15 and self.blocks[0] > 0
        self.tails = {}

        def read(key):
            with safe_open(
                str(folder / weights[key]), framework="pt", device="cpu"
            ) as f:
                return f.get_tensor(key).to(device="cuda", dtype=torch.bfloat16)

        for j in self.blocks:
            prefix = f"model.language_model.layers.{j}."
            with torch.device("meta"):
                mlp = Qwen3_5MLP(cfg, cfg.intermediate_size)
                norm = Qwen3_5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            mlp.load_state_dict(
                {k: read(prefix + "mlp." + k) for k in mlp.state_dict()}, assign=True
            )
            norm.load_state_dict(
                {"weight": read(prefix + "post_attention_layernorm.weight")},
                assign=True,
            )
            self.tails[j] = mlp.eval(), norm.eval()
            print("LOADED MLP", j, "of", self.blocks[-1])
        self.cases = json.loads((ROOT / "readout-ablation-v2/qwen.json").read_text())
        scoring.CHUNK = 100

    def collect(self, i):
        file = f"{i:03d}.pt"
        raw = load_pt(scoring.SOURCE / file)
        native = load_pt(scoring.STORE / "route-search-v2/native/qwen/test" / file)
        assert raw["revision"] == native["revision"] == REVS["qwen"]
        assert raw["ids"] == native["ids"] and raw["layers"] == list(range(63))
        assert all(raw[k] == self.cases[i][k] for k in ("task", "item", "index"))
        ids = raw["ids"]
        coords = pairs(63, self.blocks, len(ids), i)
        name = f"{i:03d}.npz"
        with (
            np.load(ROOT / "results/qwen-kv1000-v1/prompts" / name) as base,
            np.load(ROOT / "results/qwen-kv-split-v1/extra" / name) as extra,
        ):
            for f in (base, extra):
                assert (
                    str(f["item"]) == raw["item"]
                    and list(raw["labels"]) == f["targets"].tolist()
                )
            assert np.array_equal(
                coords, np.concatenate([base["keys"][7:], extra["extra_pair_keys"]])
            )
            reference = np.concatenate([base["hits"][7:], extra["hits"][:7]])
        layers = np.asarray(native["layers"])
        take = layers < 63
        assert layers[take].tolist() == self.blocks
        return (
            ids,
            raw["labels"],
            coords,
            raw["current"].cuda().bfloat16(),
            None,
            native["write"][take].cuda().bfloat16(),
            reference,
        )


class Olmo(Run):
    """Replay the previous live cache path, including OLMo attention block zero."""

    def __init__(self):
        super().__init__("olmo")
        self.tails = {
            j: (
                self.model.layers[j].mlp,
                self.model.layers[j].post_feedforward_layernorm,
            )
            for j in self.blocks
        }
        assert self.blocks == list(range(31))

    def collect(self, i):
        ids, labels = self.item(i)
        length = ids.shape[1]
        coords = pairs(self.n, self.blocks, length, i)
        with np.load(self.out / "readout" / f"{i:03d}.npz") as prev:
            assert str(prev["item"]) == self.cases[i]["item"]
            assert prev["labels"].tolist() == list(labels)
            assert prev["ids"].reshape(-1).tolist() == ids[0].tolist()
            assert np.array_equal(coords[:993], prev["coords"])
            reference = prev["jpp_ranks"][7:] <= 10
        cache = self.forward(ids[:, :-1]).past_key_values
        with Capture(self.model, self.blocks, self.blocks).hooks() as live:
            output = self.forward(ids[:, -1:], cache)
        assert output.past_key_values is not None
        # Layer zero has no preceding block, so its residual is the token embedding.
        embedding = self.model._hf_model.get_input_embeddings()(ids[:, -1:])[0, 0]
        current = torch.cat([live.states[j] for j in self.blocks])
        writes = torch.stack(
            [live.writes(j, np.arange(length), length) for j in self.blocks]
        )
        return ids[0].tolist(), labels, coords, current, embedding, writes, reference


@torch.no_grad()
def main(kind):
    assert kind in ("qwen", "olmo") and torch.cuda.device_count() == 1
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    sig = fingerprint(kind)
    print("STARTUP", kind, torch.cuda.get_device_name(), sig)
    run = Qwen() if kind == "qwen" else Olmo()
    assert len(run.cases) == (329 if kind == "qwen" else 227)
    folder = OUT / kind / "prompts"
    folder.mkdir(parents=True, exist_ok=True)
    print("READY", kind, "memory GiB", round(torch.cuda.memory_allocated() / 2**30, 2))
    start = time.monotonic()
    for i, case in enumerate(run.cases):
        dest = folder / f"{i:03d}.npz"
        if dest.exists():
            with np.load(dest) as rec:
                assert str(rec["signature"]) == sig and int(rec["index"]) == i
            continue
        ids, labels, coords, x, e, c, ref = run.collect(i)
        assert len(ids) == case["length"] == c.size(1)
        vectors, meta = readouts(
            kind, x, e, c, run.blocks, coords, run.maps, run.tails, i % 25 == 0
        )
        # All three sets of vectors have been frozen before scoring.
        result = [scoring.decode(run.model, run.mask, arm, labels) for arm in vectors]
        fields = {
            k: np.stack([row[k] for row in result]) for k in ("ranks", "top10", "ties")
        }
        ranks = fields["ranks"]
        assert ranks.shape == (3, 1000, len(labels)) and ranks.min() >= 1
        drift = (ranks[0, : len(ref)] <= 10) != ref
        scoring.commit(
            dest,
            signature=sig,
            index=i,
            names=ARMS,
            coords=coords.astype(np.int16),
            item=case["item"],
            task=case["task"],
            ids=ids,
            targets=list(labels),
            ref_hits=ref,
            **meta,
            **fields,
        )
        if i < 2 or (i + 1) % 25 == 0 or i == len(run.cases) - 1:
            print(
                "SAVED",
                i + 1,
                "/",
                len(run.cases),
                "seconds",
                round(time.monotonic() - start, 2),
                "source_count",
                meta["unique_sources"],
                "audit",
                meta["reconstruction_cosine"].min(initial=1.0),
                "ref_hit_drift",
                int(drift.sum()),
                "peak_GiB",
                round(torch.cuda.max_memory_allocated() / 2**30, 2),
            )
        del vectors, x, c, result
    print("COMPLETE", kind)


if __name__ == "__main__":
    main(sys.argv[1])
