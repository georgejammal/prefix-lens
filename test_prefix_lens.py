"""Offline tests with tiny, randomly initialized Transformers models."""

import csv
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import (
    Olmo3Config,
    Olmo3ForCausalLM,
    Qwen3_5ForCausalLM,
    Qwen3_5TextConfig,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from evaluate import best_ranks, from_hf, summarize
from prefix_lens import capture, contributions, read_step, sample_pairs


class PrefixLensTests(unittest.TestCase):
    def test_short_prefix_reuses_only_exhausted_pool(self):
        layers = list(range(7))
        coords, lookup = sample_pairs(layers, layers, 16, 0)
        self.assertEqual(len(lookup), 1000)
        self.assertEqual(len(set(map(tuple, coords))), 735)
        np.testing.assert_array_equal(lookup[:735], np.arange(735))
        self.assertEqual(set(coords[:, 2]), set(range(1, 16)))
        short, _ = sample_pairs(layers, layers, 16, 0, 100)
        np.testing.assert_array_equal(short, coords[:100])

    def test_aliases_boundary_ties_and_macro_average(self):
        scores = torch.arange(13).float()[None]
        scores[0, 1:4] = 3
        self.assertEqual(best_ranks([scores], {"target": [0, 1]}), [10])
        rows = [
            {"task": "a", "ranks": [1, 11]},
            {"task": "a", "ranks": [1]},
            {"task": "b", "ranks": [12]},
        ]
        self.assertEqual(summarize(rows)["macro"], 37.5)

    def test_published_recall(self):
        results = Path(__file__).resolve().parent / "results"
        prompts = defaultdict(dict)
        with (results / "ranks.csv").open() as f:
            for row in csv.DictReader(f):
                model = prompts[row["model"], row["layers"]]
                prompt = model.setdefault(
                    row["index"], {"task": row["task"], "ranks": []}
                )
                prompt["ranks"].append(int(row["rank_1000"]))
        self.assertEqual(len(prompts), 4)
        with (results / "recall.csv").open() as f:
            for row in csv.DictReader(f):
                if row["lens"] != "Prefix Lens":
                    continue
                items = prompts.pop((row["model"], row["layers"]))
                self.assertEqual(len(items), int(row["prompts"]))
                for name, value in summarize(items.values()).items():
                    self.assertAlmostEqual(value, float(row[name]), places=5)
        self.assertFalse(prompts)

    @torch.no_grad()
    def test_cached_step(self):
        for config, cls in (
            (Qwen3_5TextConfig, Qwen3_5ForCausalLM),
            (Olmo3Config, Olmo3ForCausalLM),
        ):
            with self.subTest(model=cls.__name__):
                self.check_model(config, cls)

    def check_model(self, config, cls):
        torch.manual_seed(42)
        cfg = config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            layer_types=(
                ["sliding_attention", "full_attention", "full_attention"]
                if config is Olmo3Config
                else ["full_attention"] * 3
            ),
            eos_token_id=1,
            attn_implementation="sdpa",
            pad_token_id=0,
        )
        hf = cls(cfg).eval()
        model = from_hf(hf, None)
        ids = torch.tensor([[2, 9, 10, 12, 5]])
        maps = {0: torch.eye(32), 1: torch.eye(32)}

        def prefill():
            return hf(ids[:, :-1], use_cache=True).past_key_values

        registry = set(ALL_ATTENTION_FUNCTIONS)
        baseline = hf(ids[:, -1:], past_key_values=prefill()).logits
        out, readout = read_step(model, maps, ids[:, -1:], prefill())
        torch.testing.assert_close(out.logits, baseline)
        self.assertEqual(set(ALL_ATTENTION_FUNCTIONS), registry)
        self.assertEqual(readout.vectors.shape, (16, 32))
        scores = torch.cat(list(readout.logits(model, torch.tensor([1]), chunk=3)))
        self.assertTrue(scores[:, 1].isneginf().all())
        self.assertTrue(scores[:, 2:].isfinite().all())

        # Reconstruct the native attention output from individual writes.
        block = model.layers[1]
        outputs = []
        gated = (
            block.self_attn.q_proj.out_features != block.self_attn.o_proj.in_features
        )
        module = block.self_attn.o_proj if gated else block.post_attention_layernorm
        cache = prefill()
        handle = module.register_forward_hook(
            lambda m, args, y: outputs.append(y[0, -1])
        )
        try:
            with capture(model, readout.coords) as taps:
                hf(ids[:, -1:], past_key_values=cache)
        finally:
            handle.remove()
        states, qkv, gates, raw = taps
        writes = contributions(block, qkv[1], range(5), 5, gates.get(1), raw.get(1))
        torch.testing.assert_close(writes.sum(0), outputs[0], atol=1e-5, rtol=1e-4)
        row = np.flatnonzero((readout.coords == [0, 1, 1]).all(1))[0]

        def unit(x):
            return x / (x.square().mean() + 1e-12).sqrt()

        expected = (unit(states[0][0]) + unit(writes[3])) / 2
        torch.testing.assert_close(readout.vectors[row], expected)


if __name__ == "__main__":
    unittest.main()
