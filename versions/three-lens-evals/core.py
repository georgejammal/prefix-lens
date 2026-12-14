"""Fixed checkpoints, residual capture and budget-matched prefix search."""

import errno
import json
import os
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from jlens.hooks import ActivationRecorder
from lens_evals.eval_utils import all_non_semantic_token_ids
from search import Ranker, extensions
from settings import ROOT, STORAGE
from workspace_lens import get_hf_model
from workspace_lens.utils import load_lens_file

HERE = Path(__file__).resolve().parent
STORE = STORAGE / "three-lens-evals"
RESULT = ROOT / "results/three-lens-evals"
NAMES = {
    "olmo": "allenai/Olmo-3-7B-Instruct",
    "qwen": "Qwen/Qwen3.6-27B",
    "gemma": "google/gemma-4-31B",
}
REVISIONS = {
    "olmo": "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc",
    "qwen": "1cda14dd71a3f47115850eb790f416f165da1cb5",
    "gemma": "5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89",
}
LENS_REV = "237dab6ea0e611d964bf407f13ba1655f1a6ae43"
LENS_REVISIONS = {
    "olmo": "fd8f1d4e89e32081c722442d784bda70bf15170e",
    "qwen": LENS_REV,
    "gemma": LENS_REV,
}


class Reader:
    def __init__(self, kind):
        name = NAMES[kind]
        rev = REVISIONS[kind]
        n = {"olmo": 32, "qwen": 64, "gemma": 60}[kind]
        if kind == "gemma":
            manifest = json.loads((STORE / "gemma-ready.json").read_text())
            assert manifest["revision"] == rev
            folder, lens_path = manifest["model"], manifest["lens"]
        elif kind == "olmo":
            folder = str(
                ROOT / "hf/hub/models--allenai--Olmo-3-7B-Instruct/snapshots" / rev
            )
            lens_path = hf_hub_download(
                "danorel/Olmo-3-7B-Instruct-jpp-lens",
                "Olmo-3-7B-Instruct_jpp_lens.pt",
                revision=LENS_REVISIONS[kind],
                local_files_only=True,
            )
        else:
            folder = str(ROOT / "hf/hub/models--Qwen--Qwen3.6-27B/snapshots" / rev)
            lens_path = hf_hub_download(
                "koayon/jpp-lenses",
                "qwen3.6-27b/lens.pt",
                revision=LENS_REV,
                local_files_only=True,
            )
        from node_cache import local_checkpoint

        print("Preparing checkpoint and lens", kind, flush=True)
        try:
            folder, lens_path = local_checkpoint(folder, lens_path)
        except OSError as error:
            if error.errno not in (errno.EDQUOT, errno.ENOSPC, errno.EROFS):
                raise
            print(
                "Local checkpoint cache unavailable, using pinned source",
                error,
                flush=True,
            )
        print("Loading model from", folder, flush=True)
        placement = {
            "model.embed_tokens": 0,
            "model.rotary_emb": 0,
            "model.norm": 0,
            "lm_head": 0,
        }
        placement.update(
            {f"model.layers.{i}": 0 if i < 14 else "cpu" for i in range(n)}
        )
        if kind == "gemma":
            # Gemma's text decoder sits beside the vision tower under model.
            placement = {
                key.replace("model.", "model.language_model.", 1): device
                for key, device in placement.items()
            }
            placement["model"] = "cpu"
        self.model = get_hf_model(
            folder,
            device_map={"": 0} if kind == "olmo" else placement,
            attn_implementation="sdpa",
            offload_buffers=True,
        )
        self.tok = self.model.tokenizer
        self.head = self.model._lm_head.weight.detach().float()
        self.gain = self.model._final_norm.weight.detach().float() + (
            1 if kind == "qwen" else 0
        )
        print("Loading lens from", lens_path, flush=True)
        lens = load_lens_file(lens_path, hf_model_name=name)
        self.maps = {
            l: m.to(device="cuda", dtype=torch.float32)
            for l, m in lens.jacobians_L_dict_FN.items()
        }
        self.full = sorted(self.maps)
        assert (
            self.model.n_layers == n
            and self.full == list(range(n - 1))
            and self.head.is_cuda
        )
        self.seven = [(n * k + 4) // 8 for k in range(1, 8)]
        self.arms = [("seven", self.seven, 6), ("all", self.full, 3)]
        self.excluded = set(all_non_semantic_token_ids(self.tok, len(self.head)))
        self.mask = torch.tensor(sorted(self.excluded), device="cuda", dtype=torch.long)
        from score import audit_scan

        audit_scan()
        print("Reader ready", kind, flush=True)

    def capture(self, id_lists):
        batch = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(x) for x in id_lists],
            batch_first=True,
            padding_value=self.tok.pad_token_id or 0,
        ).to(self.model.input_device)
        with ActivationRecorder(
            self.model.layers, at=self.full + [self.model.n_layers - 1]
        ) as rec:
            self.model.forward(batch)
            h = torch.stack([rec.activations[l] for l in self.full])
            last = rec.activations[self.model.n_layers - 1]
            logits = (
                self.model.unembed(
                    torch.stack([last[i, len(x) - 1] for i, x in enumerate(id_lists)])
                )
                .float()
                .cpu()
            )
        return h, logits

    def cache(self, h, layers, positions, mask=None):
        from score import project

        blocks = h[layers][:, positions].float()
        return project(
            blocks,
            layers,
            self.maps,
            self.head,
            self.gain,
            self.mask if mask is None else mask,
        )

    def encode(self, text):
        return self.model.encode(text)[0].tolist()


def read_queries(caches, forms, positions, layers, max_size, archive, key):
    """Pair conditions use the same count at every size, despite different surviving parents."""
    coords = [(p, l) for p in positions for l in layers]
    assert all(len(cache) == len(coords) for cache in caches)
    rankers = [
        Ranker(cache, {"target": ids}) for cache, ids in zip(caches, forms, strict=True)
    ]
    now = list(range(len(coords) - len(layers), len(coords)))
    past = list(range(now[0]))
    groups = [[(i,) for i in range(len(coords))] for _ in rankers]
    output = [{} for _ in rankers]
    archive[key + "_coords"] = np.asarray(coords, dtype=np.int32)
    for size in range(1, max_size + 1):
        if not groups[0]:
            break
        new = []
        for j, (r, gs) in enumerate(zip(rankers, groups, strict=True)):
            ranks = r.ranks(gs, [0])[:, 0]
            idx = int(ranks.argmin())
            sites = [coords[i] for i in gs[idx]]
            output[j][str(size)] = dict(
                rank=int(ranks[idx]), sites=sites, count=len(gs)
            )
            if size == 1:
                output[j]["current"] = dict(rank=int(ranks[now].min()), count=len(now))
            prefix = f"{key}_{j}_{size}"
            archive[prefix + "_ranks"] = ranks
            if size >= 3:
                archive[prefix + "_groups"] = np.asarray(gs, dtype=np.int16)
            if size == max_size:
                continue
            if size == 1:
                new.append([(i, k) for i in past for k in now])
            else:
                parents = r.beam(gs, ranks)
                archive[prefix + "_beam"] = np.asarray(parents, dtype=np.int16)
                new.append(extensions(parents, past))
        if new:
            budget = min(map(len, new))
            # Thin only when independent beams produce unequal counts. Keep a
            # deterministic uniform sample rather than favoring early positions.
            groups = [
                gs
                if len(gs) == budget
                else [
                    gs[i]
                    for i in sorted(
                        np.random.default_rng(8191 + size).choice(
                            len(gs), budget, replace=False
                        )
                    )
                ]
                for gs in new
            ]
    return output
