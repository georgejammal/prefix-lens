"""Two-GPU Qwen fit. Never send an index tensor over a GPU peer link."""

import hashlib
import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from hlens.device import staged_dispatch
import fit
from common import DATA, fit_id as original_fit_id


def directory(kind):
    return DATA / "local-slices" if kind == "qwen" else DATA


def fit_id(kind, lens):
    base = original_fit_id(kind, lens)
    if kind != "qwen":
        return base
    return hashlib.sha256(base.encode() + Path(__file__).read_bytes()).hexdigest()


class LocalSliceTrainer(fit.PooledTrainer):
    def fit_step(self, prompt, *, prompt_idx=None):
        state = self._run_fit_forward(prompt)
        # All retained token indices form one interval. Check the exact
        # upstream mask before replacing index_select with a device-local view.
        first = self.config.skip_first_n_positions
        stop = state.seq_len - 1
        assert state.source_positions_Int_P.cpu().tolist() == list(range(first, stop))
        assert state.num_source_positions == stop - first > 0
        d = self.model.d_model
        jac = {
            l: torch.empty(d, d, dtype=torch.float32, device="cpu")
            for l in self.source_layers
        }
        for start, rows, grads in self._backward_passes(state):
            for layer, grad in zip(self.source_layers, grads, strict=True):
                # The same FP32 mean as LensTrainer.fit_step. Only the
                # resulting rows move from their original GPU to host memory.
                kept = grad[:rows, first:stop, :].float()
                jac[layer][start : start + rows].copy_(kept.mean(dim=1))
            del kept, grad, grads
        self._append_position_record(state, prompt_idx)
        return jac, state.seq_len, state.num_source_positions


if __name__ == "__main__":
    kind, lens = sys.argv[1:]
    assert kind == "qwen"
    with (
        staged_dispatch(),
        patch.object(fit, "PooledTrainer", LocalSliceTrainer),
        patch.object(fit, "DATA", directory(kind)),
        patch.object(fit, "fit_id", fit_id),
    ):
        fit.run(kind, lens, int(os.environ["SLURM_ARRAY_TASK_ID"]))
