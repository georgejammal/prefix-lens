"""Paired, cached generation and end-to-end readout timing on the same devices."""

import json
import os
import random
import sys
import time
from contextlib import nullcontext
from hlens.device import staged_dispatch
from pathlib import Path
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from workspace_lens import get_hf_model
from workspace_lens.utils import load_lens_file
from lens_evals.eval_utils import all_non_semantic_token_ids
from reader import BUDGETS, Capture, sample, sites, sources, vectors

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "qwen-sweep-v3"))
from run import literal_top10, decode, STORE, commit
from jpp_eval import native_logits

sys.path.append(str(ROOT / "three-lens-evals"))
from node_cache import local_checkpoint

NAMES = {"qwen": "Qwen/Qwen3.6-27B", "olmo": "allenai/Olmo-3-7B-Instruct"}
REVS = {
    "qwen": "1cda14dd71a3f47115850eb790f416f165da1cb5",
    "olmo": "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc",
}
LENSES = {
    "qwen": (
        "koayon/jpp-lenses",
        "qwen3.6-27b/lens.pt",
        "237dab6ea0e611d964bf407f13ba1655f1a6ae43",
    ),
    "olmo": (
        "danorel/Olmo-3-7B-Instruct-jpp-lens",
        "Olmo-3-7B-Instruct_jpp_lens.pt",
        "fd8f1d4e89e32081c722442d784bda70bf15170e",
    ),
}
ARMS = ("jpp", "logit")


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def sync():
    for device in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device)


class Run:
    def __init__(self, kind):
        self.kind = kind
        self.out = (
            ROOT / "results" / HERE.name / ("qwen-staged" if kind == "qwen" else kind)
        )
        self.out.mkdir(exist_ok=True, parents=True)
        self.n = 63 if kind == "qwen" else 31
        self.anchors = [(self.n + 1) * i // 8 for i in range(1, 8)]
        name = NAMES[kind]
        folder = (
            ROOT
            / "hf/hub"
            / ("models--" + name.replace("/", "--"))
            / "snapshots"
            / REVS[kind]
        )
        hub, file, revision = LENSES[kind]
        lens_file = hf_hub_download(hub, file, revision=revision, local_files_only=True)
        folder, lens_file = local_checkpoint(folder, lens_file)
        placement = {"": 0}
        if kind == "qwen":
            assert torch.cuda.device_count() == 2
            placement = {
                "model.embed_tokens": 0,
                "model.rotary_emb": 0,
                "model.norm": 1,
                "lm_head": 1,
            }
            placement.update({f"model.layers.{i}": int(i >= 36) for i in range(64)})
        print("LOADING", kind, torch.cuda.get_device_name(), flush=True)
        self.model = get_hf_model(
            folder, device_map=placement, attn_implementation="sdpa"
        )
        self.model._hf_model.eval()
        self.device = self.model._lm_head.weight.device
        self.blocks = [
            l for l in range(self.n) if hasattr(self.model.layers[l], "self_attn")
        ]
        assert len(self.blocks) == (15 if kind == "qwen" else 31)
        jl = load_lens_file(lens_file, hf_model_name=name)
        self.maps = {
            l: m.to(self.device, torch.float32)
            for l, m in jl.jacobians_L_dict_FN.items()
        }
        assert sorted(self.maps) == list(range(self.n))
        self.vocab, self.dim = self.model._lm_head.weight.shape
        assert self.model._lm_head.weight.dtype == torch.bfloat16
        self.mask = torch.tensor(
            sorted(all_non_semantic_token_ids(self.model.tokenizer, self.vocab)),
            device=self.device,
            dtype=torch.long,
        )
        self.cases = json.loads(
            (ROOT / "readout-ablation-v2" / f"{kind}.json").read_text()
        )
        self.base_flops = 2 * (
            sum(
                p.numel()
                for layer in self.model.layers
                for p in layer.parameters()
                if p.ndim >= 2
            )
            + self.dim * self.vocab
        )
        print("READY", kind, self.blocks, flush=True)

    def item(self, i):
        case = self.cases[i]
        # Use the frozen token IDs/answers. Ignore all prior saved activations.
        record = torch.load(
            STORE / "readout-ablation-v2" / self.kind / f"{i:03d}.pt",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        assert record["revision"] == REVS[self.kind] and record["item"] == case["item"]
        return torch.tensor([record["ids"]], device=self.model.input_device), record[
            "labels"
        ]

    def forward(self, ids, cache=None):
        return self.model._hf_model(
            input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1
        )

    def collect(self, ids, i, cap=1000):
        length = ids.size(1)
        coords = sample(self.n, self.blocks, length, i, cap)
        assert len(coords) == cap - 7
        current, layers = sites(self.anchors, coords)
        cache = self.forward(ids[:, :-1]).past_key_values
        with Capture(self.model, current, layers).hooks() as live:
            result = self.forward(ids[:, -1:], cache)
        assert result.past_key_values is not None
        vals, rows = sources(live, current, coords, length, self.device)
        return coords, vals, rows

    def evaluate(self):
        folder = self.out / "readout"
        folder.mkdir(exist_ok=True)
        for i, c in enumerate(self.cases):
            path = folder / f"{i:03d}.npz"
            if path.exists():
                continue
            ids, labels = self.item(i)
            coords, vals, rows = self.collect(ids, i)
            record = {}
            for arm in ARMS:
                x = vectors(
                    vals,
                    rows,
                    coords,
                    self.anchors,
                    self.maps if arm == "jpp" else None,
                )
                scored = decode(self.model, self.mask, x, labels)
                if len(np.unique(scored["top10"], axis=0)) < 2:
                    raise RuntimeError(
                        "Collapsed vocabulary lists across all sampled sites"
                    )
                for k in ("ranks", "top10"):
                    record[arm + "_" + k] = scored[k]
            commit(
                path,
                task=c["task"],
                item=c["item"],
                index=i,
                labels=list(labels),
                ids=ids.cpu().numpy(),
                coords=coords,
                **record,
            )
            if i % 25 == 0:
                print("READOUT", i + 1, len(self.cases), flush=True)
        print("READOUT COMPLETE", len(self.cases), flush=True)

    def flops(self, length, coords, arm, current, layers):
        # Dense MACs only, two FLOPs per multiply-add. Ignore pointwise ops and sorting.
        d = self.dim
        width = self.model.layers[self.blocks[0]].self_attn.o_proj.in_features
        count = len(np.unique(coords[:, 1:], axis=0))
        return dict(
            base=self.base_flops
            + 4
            * width
            * length
            * sum(hasattr(b, "self_attn") for b in self.model.layers),
            qk=2 * len(layers) * width * length,
            output=2 * count * d * width,
            transport=2 * (len(current) + count) * d * d if arm == "jpp" else 0,
            vocab=2 * (len(coords) + 7) * d * self.vocab,
        )

    def timed(self, ids, index, arm, budget):
        # Fresh prefix each time: Qwen's recurrent cache mutates during a decode step.
        cache = self.forward(ids[:, :-1]).past_key_values
        length = ids.size(1)
        sync()
        start = time.perf_counter()
        if not budget:
            out = self.forward(ids[:, -1:], cache)
        else:
            coords = (
                sample(self.n, self.blocks, length, index, budget)
                if budget > 7
                else np.empty((0, 3), dtype=int)
            )
            current, layers = sites(self.anchors, coords)
            with Capture(self.model, current, layers).hooks() as live:
                out = self.forward(ids[:, -1:], cache)
        token = out.logits[0, -1].argmax()
        if budget:
            values, rows = sources(live, current, coords, length, self.device)
            x = vectors(
                values, rows, coords, self.anchors, self.maps if arm == "jpp" else None
            )
            lists = torch.cat(
                [
                    literal_top10(native_logits(self.model, part, self.mask))[0]
                    for part in x.split(192)
                ]
            )
        sync()
        ms = 1000 * (time.perf_counter() - start)
        assert not budget or lists.shape == (budget, 10)
        cost = self.flops(length, coords, arm, current, layers) if budget else {}
        return dict(
            arm=arm, budget=budget, ms=ms, token=int(token), length=length, flops=cost
        )

    def latency(self):
        # Two prompts per task. Benchmark on identical positions in each replay.
        rng = random.Random(4109)
        indices = []
        for task in sorted({c["task"] for c in self.cases}):
            group = [i for i, c in enumerate(self.cases) if c["task"] == task]
            indices.extend([group[0], group[len(group) // 2]])
        modes = [("normal", 0)] + [(a, b) for a in ARMS for b in (7, *BUDGETS)]
        hardware = [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ]
        ids, _ = self.item(indices[0])
        for a, b in modes:
            self.timed(ids, indices[0], a, b)
        for i in indices:
            ids, _ = self.item(i)
            for repeat in range(3):
                path = self.out / "latency" / f"{i:03d}-{repeat}.json"
                if path.exists():
                    continue
                rng.shuffle(modes)
                rows = [self.timed(ids, i, a, b) for a, b in modes]
                assert len({v["token"] for v in rows}) == 1
                save(
                    path,
                    dict(
                        index=i,
                        repeat=repeat,
                        hardware=hardware,
                        job=os.getenv("SLURM_JOB_ID"),
                        rows=rows,
                    ),
                )
            print("TIMING", i, flush=True)
        print("TIMING COMPLETE", flush=True)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    run = Run(sys.argv[1])
    with staged_dispatch() if run.kind == "qwen" else nullcontext():
        ids, _ = run.item(0)
        logits = run.forward(ids).logits.float()
        if not torch.isfinite(logits).all() or logits.std() < 1e-4:
            raise RuntimeError("Invalid model output on hardware preflight")
        print(
            "PREFLIGHT",
            run.model.tokenizer.decode([int(logits[0, -1].argmax())]),
            flush=True,
        )
        if sys.argv[2] == "live":
            run.evaluate()
            run.latency()
        else:
            from interventions import run_task

            run_task(run, sys.argv[2])


if __name__ == "__main__":
    main()
