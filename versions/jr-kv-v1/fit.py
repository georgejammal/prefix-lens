"""Fit pooled Jacobians using the released trainer, with resumable prompt shards."""

import csv
import gc
import hashlib
import json
import os
import sys
import time

import torch
from hlens.device import staged_dispatch
from workspace_lens import get_hf_model
from workspace_lens.config import LensConfig
from workspace_lens.fitting.jacobian_fitting import LensTrainer
from workspace_lens.lrp import apply_lrp_rules_for_mode
from common import (
    DATA,
    MODELS,
    MODES,
    N,
    OUT,
    PROMPTS,
    PROMPT_SHA,
    ROOT,
    fit_id,
    save_json,
    shard_indices,
    snapshot,
)


# Fit and score Jacobian and relevance-based baseline lenses used in the reproduction.


class PooledTrainer(LensTrainer):
    """The same graph surgery as ExpertJacobianRelPTrainer, without clustering."""

    applies_lrp_rules = True
    checked_graph = False

    def _run_fit_forward(self, prompt):
        with apply_lrp_rules_for_mode(self.model, self.config.lrp_mode) as report:
            state = super()._run_fit_forward(prompt)
        if self.config.lrp_mode == "rlens":
            assert report is not None and report.mlp_rule and report.ln_rule
        else:
            assert report is None
        if not self.checked_graph:
            counts = (len(report.ln_rule), len(report.mlp_rule)) if report else (0, 0)
            print(
                "GRAPH",
                self.config.lrp_mode,
                "norms/mlps",
                counts,
                "positions",
                state.num_source_positions,
                "rows",
                self.config.jacobian_rows_per_pass,
            )
            self.checked_graph = True
        return state

    def _backward_passes(self, state):
        for start, rows, grads in super()._backward_passes(state):
            if not self.position_records and (start == 0 or start % 1024 == 0):
                assert all(torch.isfinite(g[0]).all() for g in (grads[0], grads[-1]))
                print("GRADIENTS", start + rows, "/", self.model.d_model, "rows")
            yield start, rows, grads


def load_model(kind):
    placement = {"": 0}
    if kind == "qwen":
        assert torch.cuda.device_count() == 2
        placement = {
            "model.embed_tokens": 0,
            "model.rotary_emb": 0,
            "model.norm": 1,
            "lm_head": 1,
        }
        placement.update({f"model.layers.{i}": int(i >= 32) for i in range(64)})
    model = get_hf_model(
        str(snapshot(kind)), device_map=placement, attn_implementation="sdpa"
    )
    model._hf_model.eval().requires_grad_(False)
    assert model.n_layers == N[kind] + 1
    assert model.d_model == (5120 if kind == "qwen" else 4096)
    return model


def run(kind, lens, shard):
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("highest")
    tag = fit_id(kind, lens)
    path = DATA / kind / lens / f"shard-{shard}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    status = OUT / kind / lens / f"shard-{shard}.json"
    ids = shard_indices(kind, shard)
    assert hashlib.sha256(PROMPTS.read_bytes()).hexdigest() == PROMPT_SHA
    prompts = json.loads(PROMPTS.read_text())[:64]
    assert len(prompts) == 64
    if kind == "qwen":
        with (ROOT / "artifacts/published-model-wikitext-tokens.csv").open() as f:
            manifest = list(csv.DictReader(f))[:64]
    print("LOADING", kind, lens, ids, torch.cuda.get_device_name())
    model = load_model(kind)
    rows = (
        16
        if kind == "qwen" or torch.cuda.get_device_properties(0).total_memory < 32e9
        else 32
    )
    cfg = LensConfig(
        hf_model_name=MODELS[kind],
        checkpoint_name=f"{kind}-{lens}",
        source_layers=list(range(N[kind])),
        max_seq_len=128,
        skip_first_n_positions=16,
        relative_end_transport_layer=-1,
        jacobian_rows_per_pass=rows,
        lrp_mode=MODES[lens],
    )
    trainer = PooledTrainer(cfg, model, prompts)
    sums = trainer.jacobian_sum_L_dict_FN
    if path.exists():
        ckpt = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        assert ckpt["signature"] == tag and ckpt["shard"] == shard
        trainer.position_records = ckpt["records"]
        assert [x["prompt_idx"] for x in trainer.position_records] == ids[
            : len(trainer.position_records)
        ]
        for layer, matrix in sums.items():
            matrix.copy_(ckpt["sums"][layer])
        del ckpt
    print("READY", kind, lens, "resumed", len(trainer.position_records), "of", len(ids))
    for i in ids[len(trainer.position_records) :]:
        start = time.monotonic()
        while True:
            try:
                # fit_step allocates per-prompt results. It leaves the running
                # sums untouched on OOM, so retrying cannot double-count a row.
                jac, length, count = trainer.fit_step(prompts[i], prompt_idx=i)
                break
            except torch.cuda.OutOfMemoryError:
                if cfg.jacobian_rows_per_pass == 1:
                    raise
                cfg.jacobian_rows_per_pass //= 2
                print("RETRY", i, "rows", cfg.jacobian_rows_per_pass)
            gc.collect()
            torch.cuda.empty_cache()
        record = trainer.position_records[-1]
        assert record["source_positions"] == list(range(16, length - 1))
        if kind == "qwen":
            assert record["token_ids_sha256"] == manifest[i]["token_sha256"]
            assert count == int(manifest[i]["kept"])
        # Upstream fit_step averages each prompt over its valid positions.
        # Recover sums before merging, as in the pooled J++ baselines.
        for layer, matrix in jac.items():
            assert torch.isfinite(matrix).all() and matrix.norm() > 0, (i, layer)
            sums[layer].add_(matrix, alpha=count)
        del jac
        record["rows"] = cfg.jacobian_rows_per_pass
        record["seconds"] = round(time.monotonic() - start, 3)
        done = len(trainer.position_records)
        print("PROMPT", i, done, "/", len(ids), record["seconds"], "s")
        if done == 1 or done % 4 == 0 or done == len(ids):
            tmp = path.with_suffix(".tmp")
            torch.save(
                dict(
                    signature=tag,
                    shard=shard,
                    config=cfg.to_dict(),
                    records=trainer.position_records,
                    sums=sums,
                ),
                tmp,
            )
            tmp.replace(path)
            save_json(
                status,
                dict(
                    signature=tag,
                    shard=shard,
                    records=trainer.position_records,
                    done=done,
                    total=len(ids),
                    gpu=torch.cuda.get_device_name(),
                    peak_bytes=[
                        torch.cuda.max_memory_allocated(d)
                        for d in range(torch.cuda.device_count())
                    ],
                ),
            )
            print("CHECKPOINT", done, "of", len(ids))
    print("FIT COMPLETE", kind, lens, shard)


if __name__ == "__main__":
    with staged_dispatch():
        run(sys.argv[1], sys.argv[2], int(os.environ["SLURM_ARRAY_TASK_ID"]))
