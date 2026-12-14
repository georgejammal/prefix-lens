"""Native J++ decoding and scoring for the new Qwen readouts.

Select readouts without labels. Keep their masked logits until evaluation:
a fixed-width list of IDs loses candidates tied across the cutoff.
"""

from collections.abc import Sequence

import torch


@torch.inference_mode()
def native_logits(
    model, readouts: torch.Tensor, excluded_ids: Sequence[int] | torch.Tensor
):
    """Decode [readout, hidden] vectors through the original model wrapper.

    Pass raw FP32 J_l h for singletons, or the completed mixture for a group.
    model.unembed casts to the head dtype (BF16 on Qwen) before final norm.
    """
    if readouts.ndim != 2:
        raise ValueError("Expected a matrix of readout vectors")
    logits = model.unembed(readouts).float()
    ids = torch.as_tensor(excluded_ids, dtype=torch.long, device=logits.device)
    return logits.index_fill_(1, ids, -torch.inf)


@torch.inference_mode()
def target_ranks(selected_logits: torch.Tensor, accepted_ids: Sequence[int]):
    """Return one rank per frozen readout for one target's accepted token IDs.

    Batched version of J++ min_rank_over_candidates. Apply this only after
    selection, then take the minimum over retained rows for best-hit recall.
    """
    if selected_logits.ndim != 2 or selected_logits.size(0) == 0:
        raise ValueError("Expected at least one selected readout")
    if len(accepted_ids) == 0:
        raise ValueError("The target has no accepted token IDs")
    ids = torch.as_tensor(accepted_ids, dtype=torch.long, device=selected_logits.device)
    best = selected_logits.index_select(1, ids).amax(dim=1, keepdim=True)
    if not torch.isfinite(best).all():
        raise ValueError("No finite target score. Check the exclusion mask and logits.")
    return 1 + (selected_logits > best).sum(dim=1)
