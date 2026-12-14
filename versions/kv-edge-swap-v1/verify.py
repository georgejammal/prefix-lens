"""Independent checks on attention replacement and official scoring."""

from contextlib import ExitStack
from types import SimpleNamespace
import json
import pandas as pd
import torch
from workspace_lens.tests.tiny_qwen import wrap_tiny_qwen3_5, random_tiny_qwen_input_ids
from lens_evals.causal_evals.probe_swap import probe_swap_success_table
import edge
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "outputs" / "kv-edge-swap-v1"


@torch.no_grad()
def check_attention():
    torch.set_num_threads(2)
    model = wrap_tiny_qwen3_5(num_layers=9)
    model._hf_model.bfloat16().eval()
    model._hf_model.set_attn_implementation("sdpa")
    bank = torch.randn(8, 32, 32)
    run = SimpleNamespace(
        model=model,
        device=torch.device("cpu"),
        blocks=[2, 5],
        bank=bank,
        n=8,
        maps=bank,
        mask=[],
    )
    ids = random_tiny_qwen_input_ids(seq_len=70)
    clean, states, writes, checks = edge.record(run, ids)
    s = edge.choose(run, 1, states, writes, [21])
    # Compare a serial calculation at both endpoints of the draw order.
    for row in (0, 17, 830, 999, s["winner"]):
        a, b, lag = s["pair_coords"][row]
        h = bank[a] @ states[a][-1].float()
        w = bank[b] @ writes[b][-1 - lag].float()
        z = (edge.rms(h) + edge.rms(w)) / 2
        x = model.unembed(z[None])[0]
        assert 1 + int((x > x[21]).sum()) == s["pair_ranks"][row]
    j = 5
    A = edge.basis(run, j, [21, 23])
    for p in (0, 3, 68):
        for k in (None, 1.0, 4.0):
            seen = []

            def observe(m, a, out):
                seen.append(out[0].clone())

            with ExitStack() as stack:
                stats = {}
                attn = model.layers[j].self_attn
                stack.callback(attn.register_forward_hook(observe).remove)
                edge.edit_attention(run, stack, j, p, writes[j], A, k, stats)
                stack.callback(attn.register_forward_hook(observe).remove)
                edge.forward(model, ids)
            y, actual = seen
            assert torch.equal(y[:, :-1], actual[:, :-1])
            c = writes[j][p].double()
            # Independent two-column normal-equations solution, full precision.
            basis = A.double()
            coeff = torch.linalg.solve(basis.T @ basis, basis.T @ c)
            delta = -c if k is None else basis @ (k * coeff.flip(0) - coeff)
            expected = (y[0, -1].double() + delta).bfloat16()
            torch.testing.assert_close(actual[0, -1], expected, rtol=0, atol=0)
            assert stats["difference_from_clean"] == 0
    print(
        "Serial source lookbacks, live attention deltas, sink, penultimate, all untouched positions OK"
    )


def check_scores():
    data = []
    for path in sorted((OUT / "qwen").glob("???.json")):
        d = json.loads(path.read_text())
        for r in d["rows"]:
            data.append(
                dict(
                    lens=r["method"],
                    scale=r["scale"] or -1.0,
                    variant="main",
                    clean_baseline_word_rank=d["clean"]["original_rank"],
                    clean_success_word_rank=d["clean"]["swap_rank"],
                    success_word_rank=r["swap_rank"],
                )
            )
    if not data:
        return
    results = probe_swap_success_table(pd.DataFrame(data))
    grid = pd.read_csv(OUT / "grid.csv").fillna({"strength": -1.0})
    assert len(grid) == len(results) == 29
    for r in grid.itertuples():
        x = results[(results.lens == r.method) & (results.scale == r.strength)].iloc[0]
        assert (r.top1, r.eligible1, r.top5, r.eligible5) == (
            x.top1_hits,
            x.top1_trials,
            x.top5_hits,
            x.top5_trials,
        )
    print("Official J++ top-1 and top-5 tables match across all 29 settings")


if __name__ == "__main__":
    check_attention()
    check_scores()
