"""Directional transport derivatives for one replaced block-output activation."""

from contextlib import ExitStack
import torch
from torch.func import jvp, vjp

from jlens.hooks import ActivationRecorder
from workspace_lens.lrp.lrp import apply_lrp_rules_for_mode
from workspace_lens.utils import get_position_mask_with_early_skips


class TransportGraph:
    """Cache the unmodified prefix and the keyword arguments for replay of the exact suffix.

    The capture assumes a dense single-stream architecture with a tensor first positional
    input to each block and no mutable KV cache. All experiments use inference-time weights.
    """

    def __init__(self, model, ids, layer, skip=16):
        self.model, self.layer = model, layer
        self.blocks = list(model.layers[layer + 1 :])
        if not self.blocks:
            raise ValueError("transport requires a nonempty suffix")
        self.args = []

        def save_call(module, args, kwargs):
            if len(args) > 1 or kwargs.get("past_key_values") is not None:
                raise ValueError(
                    "capture requires keyword block metadata and a disabled KV cache"
                )
            self.args.append({k: v for k, v in kwargs.items() if k != "hidden_states"})

        with torch.no_grad(), ExitStack() as stack:
            for block in self.blocks:
                handle = block.register_forward_pre_hook(save_call, with_kwargs=True)
                stack.callback(handle.remove)
            rec = stack.enter_context(
                ActivationRecorder(model.layers, at=[layer, model.n_layers - 1])
            )
            model.forward(ids)
            self.base = rec.activations[layer].detach()
            self.target = rec.activations[model.n_layers - 1].detach()
        if self.base.ndim != 3 or self.base.shape[0] != 1:
            raise ValueError("expected one single-stream prompt")
        if len(self.args) != len(self.blocks):
            raise ValueError("some captured blocks were skipped or reused")
        self.keep = get_position_mask_with_early_skips(ids.shape[1], skip).to(
            self.base.device
        )

    def suffix(self, hidden):
        for block, kwargs in zip(self.blocks, self.args, strict=True):
            output = block(hidden, **kwargs)
            hidden = output if torch.is_tensor(output) else output[0]
        return hidden

    def G(self, h, s):
        hidden = torch.cat(
            (self.base[:, :s], h.reshape(1, 1, -1), self.base[:, s + 1 :]), dim=1
        )
        # Slice before masking so unreachable target positions do not contribute a constant.
        return self.suffix(hidden)[0, s:][self.keep[s:]].sum(0)

    def derivatives(self, s, mode="none"):
        return Directions(
            lambda h: self.G(h, s), lambda: apply_lrp_rules_for_mode(self.model, mode)
        )


class Directions:
    """The caller selects the plain graph or a patched graph by its context factory."""

    def __init__(self, function, context):
        self.function = function
        self.context = context

    def jvp(self, h, v):
        with self.context():
            return jvp(self.function, (h,), (v,))[1]

    def d2(self, h, v):
        with self.context():
            return jvp(lambda x: jvp(self.function, (x,), (v,))[1], (h,), (v,))[1]

    def d2_fd(self, h, v, eps):
        return (self.jvp(h + eps * v, v) - self.jvp(h - eps * v, v)) / (2 * eps)

    def vjp(self, h, cot):
        with self.context():
            return vjp(self.function, h)[1](cot)[0]

    def hvp(self, h, v, cot):
        with self.context():
            return jvp(lambda x: vjp(self.function, x)[1](cot)[0], (h,), (v,))[1]

    def rebuilt_gradient_direction(self, h, v, cot, eps):
        return (self.vjp(h + eps * v, cot) - self.vjp(h - eps * v, cot)) / (2 * eps)
