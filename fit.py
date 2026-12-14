"""Optional calibration from the frozen development and arithmetic prompts."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

from prefix_lens import MODELS, ROOT, data, dispatch, load_features
from versions.residual_binding.fitting import fit


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=MODELS)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    path = args.output or ROOT / "weights" / f"{args.model}.safetensors"
    if path.exists():
        cli.error(
            f"{path} already exists. Specify a new --output to preserve the checkpoint."
        )

    torch.set_float32_matmul_precision("highest")
    cases = data(args.model, "calibration")["cases"]
    bank = load_features(args.model, calibration=True)
    model = bank.model
    # Cache each example's features once. No evaluation labels enter this script.
    xs, ys = [], []
    with dispatch(model), torch.no_grad():
        for case in cases:
            ids = torch.tensor([case["ids"]], device=model.input_device)
            h, c, _ = bank.extract(ids)
            xs.append(h)
            ys.append(c)

    # The Qwen final RMSNorm uses 1 + weight. OLMo uses weight directly.
    gain = model._final_norm.weight.detach().float()
    if args.model == "qwen":
        gain = 1 + gain
    binding = fit(torch.stack(xs), torch.stack(ys), cases, model._lm_head.weight, gain)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(binding.cpu().state_dict(), str(path))
    print(f"Saved Residual Binding factors to {path}")


if __name__ == "__main__":
    main()
