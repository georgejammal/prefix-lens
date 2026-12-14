"""Check the baseline precision bridge and measure second-order time by sequence length."""

import json
import time
from pathlib import Path

import pandas as pd
import torch
import jpp_cli as cli
from h_bootstrap import summarize
from hlens.graph import TransportGraph
from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner
from workspace_lens import get_hf_model


def main():
    root = Path("..").resolve()
    name = "Qwen/Qwen3-1.7B"
    tag = name.split("/")[-1]
    model = get_hf_model(name, attn_implementation="sdpa")
    model._hf_model.eval().requires_grad_(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = root / "artifacts" / tag
    layers = [i * model.n_layers // 8 for i in range(1, 8)]
    _, items, excluded = cli.load_items_and_exclusions(
        model,
        eval_data_dir="data/jlens/evaluations",
        correctness_csv=str(root / "results/R1" / tag / "correctness.csv"),
        hf_model_name=name,
        layers=layers,
        readout_max_seq_len=512,
        items_spec="fit:0",
    )
    jpp = cli.load_lenses(
        [str(out / "Jpp.pt")], model, hf_model_name=name, layers=layers
    )["Jpp"]
    ranks = []
    for dtype, backend in [("bf16", "sdpa"), ("bf16", "eager"), ("fp32", "eager")]:
        if dtype == "fp32":
            model._hf_model.float()
        model._hf_model.set_attn_implementation(backend)
        method = f"{dtype}_{backend}"
        ranks.append(
            ReadoutEvalRunner(
                model,
                {method: jpp},
                layers=layers,
                max_seq_len=512,
                excluded_token_ids=excluded,
            ).run(items)
        )
    df = pd.concat(ranks, ignore_index=True)
    v = root / "results/V9" / tag
    df.to_csv(v / "readout-precision-fit-ranks.csv.gz", index=False)
    stats = summarize(df, references=["bf16_sdpa"])
    stats.to_csv(v / "readout-precision-summary.csv", index=False)
    coords = ["eval", "item", "intermediate", "layer"]
    wide = df.pivot(index=coords, columns="lens", values="rank")
    observed = {}
    for name in ("bf16_eager", "fp32_eager"):
        observed[name] = {
            "same_rank_fraction": float((wide[name] == wide.bf16_sdpa).mean()),
            "same_top10_fraction": float(
                ((wide[name] <= 10) == (wide.bf16_sdpa <= 10)).mean()
            ),
        }
    (v / "readout-precision.json").write_text(
        json.dumps(
            dict(n_fit=len(items), reference="bf16_sdpa", checks=observed), indent=2
        )
    )
    torch.manual_seed(101)
    docs = json.loads((root / "artifacts/prompts.json").read_text())
    records = []
    for length in (32, 64, 128):
        ids = model.encode(docs[0], max_length=length)
        for l in layers:
            graph = TransportGraph(model, ids, l)
            h = graph.base[0, 20]
            v = torch.randn_like(h)
            f = graph.derivatives(20, "rlens")
            f.d2(h, v)
            for op in ("jvp", "d2"):
                for trial in range(3):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    t = time.monotonic()
                    getattr(f, op)(h, v)
                    torch.cuda.synchronize()
                    records.append(
                        dict(
                            layer=l,
                            length=length,
                            operation=op,
                            trial=trial,
                            seconds=time.monotonic() - t,
                            peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                        )
                    )
    pd.DataFrame(records).to_csv(
        root / "results/V10" / tag / "length-cost.csv", index=False
    )


if __name__ == "__main__":
    main()
