"""Check the independent released OLMo lens using the same grades, split and readout code."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from huggingface_hub import hf_hub_download
import jpp_cli as cli
from h_prepare import metadata
from h_bootstrap import summarize
from hlens.tuned import load_tuned
from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner
from workspace_lens import get_hf_model
from workspace_lens.utils import load_lens_file


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="..")
    p.add_argument("--tuned", action="store_true")
    args = p.parse_args()
    start = time.monotonic()
    root = Path(args.root).resolve()
    name = "allenai/Olmo-3-7B-Instruct"
    tag = name.split("/")[-1]
    dest = root / "results/R6" / tag
    dest.mkdir(parents=True, exist_ok=True)
    model = get_hf_model(name, attn_implementation="sdpa")
    model._hf_model.eval().requires_grad_(False)
    layers = [i * model.n_layers // 8 for i in range(1, 8)]
    _, items, excluded = cli.load_items_and_exclusions(
        model,
        eval_data_dir="data/jlens/evaluations",
        correctness_csv=str(root / "results/R1" / tag / "correctness.csv"),
        hf_model_name=name,
        layers=layers,
        readout_max_seq_len=512,
        items_spec="held-out:0",
    )
    path = hf_hub_download(
        "danorel/Olmo-3-7B-Instruct-jpp-lens",
        "Olmo-3-7B-Instruct_jpp_lens.pt",
        revision="fd8f1d4e89e32081c722442d784bda70bf15170e",
        local_files_only=True,
    )
    with open(path, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    assert digest == "6847cfb38a14d7cf0049efff80364d051d69ec91998e44177e7fb5b4b9732451"
    lenses = cli.load_lenses(["logit"], model, hf_model_name=name, layers=layers)
    lenses["Jpp"] = load_lens_file(path, hf_model_name=name)
    if args.tuned:
        lenses["Tuned"] = load_tuned(
            root / "artifacts" / tag / "tuned.pt", model.input_device
        )
    runner = ReadoutEvalRunner(
        model, lenses, layers=layers, max_seq_len=512, excluded_token_ids=excluded
    )
    df = runner.run(items)
    df.to_csv(dest / "held-out-ranks.csv.gz", index=False)
    stats = summarize(df, references=list(lenses))
    stats.to_csv(dest / "summary.csv", index=False)
    (dest / "result.json").write_text(
        json.dumps(
            {
                **metadata(name, model, start, args),
                "released_sha256": digest,
                "n_items": len(items),
                "layers": layers,
                "scores": stats.query(
                    'eval=="macro" and k==10 and weighting=="item" and reference==""'
                ).to_dict("records"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
