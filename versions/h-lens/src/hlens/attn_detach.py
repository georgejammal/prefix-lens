"""Qwen3 eager-attention probability detach for the explicit attention ablation."""

from contextlib import contextmanager
from unittest.mock import patch
import torch
from transformers.models.qwen3 import modeling_qwen3 as qwen


@contextmanager
def detached_attention():
    def forward(
        module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs
    ):
        keys = qwen.repeat_kv(key, module.num_key_value_groups)
        values = qwen.repeat_kv(value, module.num_key_value_groups)
        scores = torch.matmul(query, keys.transpose(2, 3)) * scaling
        if attention_mask is not None:
            scores = scores + attention_mask
        probs = torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float32).to(
            query.dtype
        )
        probs = torch.nn.functional.dropout(
            probs, p=dropout, training=module.training
        ).detach()
        output = torch.matmul(probs, values).transpose(1, 2).contiguous()
        return output, probs

    with patch.object(qwen, "eager_attention_forward", forward):
        yield
