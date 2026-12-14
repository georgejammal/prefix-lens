"""Exact released-paper-checkpoint comparison using its shipped grades and seed-0 split."""

import argparse, fcntl, hashlib, json, time
from pathlib import Path
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
import jpp_cli as cli
from h_prepare import metadata
from hlens.device import ShardedJacobian, gpu_transfer, staged_dispatch
from hlens.hybrid import HybridReadout
from lens_evals.readout_evals.readout_eval_scoring import pass_at_k_over_layers
from h_bootstrap import summarize
from hlens.tuned import fit_tuned, load_tuned
from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner
from workspace_lens import get_hf_model
from workspace_lens.lenses.jacobian_lens import JacobianLens
from workspace_lens.utils import load_lens_file, record_activations


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="..")
    p.add_argument("--cpu-offload", action="store_true")
    a = p.parse_args()
    start = time.monotonic()
    root = Path(a.root).resolve()
    name = "Qwen/Qwen3.6-27B"
    tag = name.split("/")[-1]
    out = root / "artifacts" / tag
    out.mkdir(exist_ok=True, parents=True)
    dest = root / "results/R7" / tag
    dest.mkdir(exist_ok=True, parents=True)
    guard = (out / "paper-comparison.lock").open("a")
    try:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another allocation holds the paper comparison lock", flush=True)
        return
    if (dest / "result.json").exists():
        return
    count = torch.cuda.device_count()
    if count >= 2:
        signal = torch.arange(16384, dtype=torch.float32)
        transport = {}
        for left, right in [
            (x, y) for x in range(count) for y in range(count) if x != y
        ]:
            start_signal = signal.to(torch.device("cuda", left))
            goal = torch.device("cuda", right)
            native = start_signal.to(goal).cpu()
            staged = gpu_transfer(start_signal, goal).cpu()
            transport[f"{left}_to_{right}"] = dict(
                native_absmax=float((native - signal).abs().max()),
                staged_absmax=float((staged - signal).abs().max()),
            )
            if not torch.equal(staged, signal):
                raise RuntimeError("host-staged GPU transfer failed")
        (dest / "transfer-diagnostic.json").write_text(json.dumps(transport, indent=2))
    if a.cpu_offload and count == 1:
        memory = torch.cuda.get_device_properties(0).total_memory / 2**30
        resident = 36 if memory > 40 else 14
        mapping = {
            "model.embed_tokens": 0,
            "model.rotary_emb": 0,
            "model.norm": 0,
            "lm_head": 0,
        }
        mapping.update(
            {f"model.layers.{l}": 0 if l < resident else "cpu" for l in range(64)}
        )
        model = get_hf_model(
            name, attn_implementation="sdpa", device_map=mapping, offload_buffers=True
        )
    elif count == 1 and torch.cuda.get_device_properties(0).total_memory >= 75 * 2**30:
        model = get_hf_model(name, attn_implementation="sdpa", device_map={"": 0})
    elif count == 2:
        model = get_hf_model(
            name,
            attn_implementation="sdpa",
            device_map="auto",
            max_memory={0: "32GiB", 1: "34GiB", "cpu": "32GiB"},
        )
    elif count == 3:
        model = get_hf_model(
            name,
            attn_implementation="sdpa",
            device_map="auto",
            max_memory={0: "20GiB", 1: "20GiB", 2: "20GiB", "cpu": "32GiB"},
        )
    else:
        raise RuntimeError(
            "requires sufficient aggregate memory for the full checkpoint"
        )
    model._hf_model.eval().requires_grad_(False)
    torch.manual_seed(0)
    native_unembed = model.unembed
    model.unembed = lambda h: native_unembed(
        gpu_transfer(h, model._lm_head.weight.device)
    )
    if count >= 2:
        from huggingface_hub.constants import HF_HUB_CACHE
        from safetensors import safe_open

        snap = (
            Path(HF_HUB_CACHE)
            / "models--Qwen--Qwen3.6-27B/snapshots/1cda14dd71a3f47115850eb790f416f165da1cb5"
        )
        weights = json.loads((snap / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        checked_weights = {}
        for l in (0, 16, 31, 32, 47, 63):
            suffix = f"layers.{l}.mlp.down_proj.weight"
            key = next(k for k in weights if k.endswith(suffix))
            with safe_open(snap / weights[key], framework="pt", device="cpu") as src:
                expected = src.get_slice(key)[:4, :16].float()
            actual = model.layers[l].mlp.down_proj.weight[:4, :16].cpu().float()
            checked_weights[str(l)] = float((expected - actual).abs().max())
        (dest / "loaded-weight-check.json").write_text(
            json.dumps(checked_weights, indent=2)
        )
        if any(checked_weights.values()):
            raise ValueError(
                f"loaded checkpoint differs from pinned shards {checked_weights}"
            )
    devices = {str(v) for v in model._hf_model.hf_device_map.values()}
    if "disk" in devices or ("cpu" in devices and not a.cpu_offload):
        raise RuntimeError(f"unintended model offload {devices}")
    layers = [8, 16, 24, 32, 40, 48, 56]
    _, items, ex = cli.load_items_and_exclusions(
        model,
        eval_data_dir="data/jlens/evaluations",
        correctness_csv="data/jlens/evaluations/model_correctness.csv",
        hf_model_name=name,
        layers=layers,
        readout_max_seq_len=512,
        items_spec="held-out:0",
    )
    expected = pd.read_csv(root / "artifacts/published-model-split.csv")
    expected = expected[expected.split == "held-out"]
    if (
        set(zip(expected["eval"], expected.item))
        != {(i.eval_slug, i.name) for i in items}
        or len(items) != 329
        or len(ex) != 6116
    ):
        raise ValueError("published model's split or mask mismatch")
    # A zero residual stream can make all tied ranks look excellent. Test the model itself first.
    wiki = json.loads((root / "artifacts/prompts.json").read_text())
    ids, act = record_activations(model, wiki[0], 128, [*layers, model.n_layers - 1])
    checked = {int(l): float(x.float().square().mean().sqrt()) for l, x in act.items()}
    if any(not (1e-7 < v < 1e6) for v in checked.values()):
        raise ValueError(f"invalid per-block RMS {checked}")
    probes = [i for i in items if i.eval_slug == "multihop"][:6]
    sanity = cli.readout_runner(
        model, layers=layers, max_seq_len=512
    ).grade_model_correctness(probes, hf_model_name=name)
    sanity.to_csv(dest / "model-sanity.csv", index=False)
    if int(sanity[name].sum()) < 5:
        raise ValueError("model failed known-correct paper probes")
    (dest / "model-sanity.json").write_text(
        json.dumps(
            dict(
                activation_rms=checked,
                known_correct=int(sanity[name].sum()),
                tried=len(sanity),
                gpu_count=count,
            ),
            indent=2,
        )
    )
    if (
        not (out / "tuned.pt").exists()
        or not (dest / "tuned-audit-passed.json").exists()
    ):
        prompts = json.loads((root / "artifacts/prompts.json").read_bytes())
        val = fit_tuned(model, layers, prompts, out)
        (dest / "tuned-fit.json").write_text(json.dumps(val, indent=2))
        init = [v["validation_kl"] for v in val["validation"] if v["epoch"] == 0]
        if min(init) < 1e-5 or not all(torch.isfinite(torch.tensor(init))):
            raise RuntimeError("invalid identity-translator KL")
        token_manifest = root / "artifacts/published-model-wikitext-tokens.csv"
        if token_manifest.exists():
            hashes = pd.read_csv(token_manifest).token_sha256.iloc[:64].tolist()
            if hashes != [x["ids_sha256"] for x in val["fit_positions"]]:
                raise ValueError("paper WikiText token identities differ")
        (dest / "tuned-audit-passed.json").write_text(
            json.dumps(
                {
                    "initial_kl_by_layer": init,
                    "token_hashes_verified": token_manifest.exists(),
                }
            )
        )
    pp = hf_hub_download(
        "koayon/jpp-lenses",
        "qwen3.6-27b/lens.pt",
        revision="237dab6ea0e611d964bf407f13ba1655f1a6ae43",
        local_files_only=True,
    )
    obj = load_lens_file(pp, hf_model_name=name)
    compact = ShardedJacobian(
        {l: obj.jacobians_L_dict_FN[l] for l in layers},
        {l: act[l].device for l in layers},
    )
    del obj
    methods = cli.load_lenses(["logit"], model, hf_model_name=name, layers=layers)
    methods.update(Jpp=compact, Tuned=load_tuned(out / "tuned.pt", model.input_device))
    lockpath = dest / "hybrid-locked.json"
    if not lockpath.exists():
        _, fit, _ = cli.load_items_and_exclusions(
            model,
            eval_data_dir="data/jlens/evaluations",
            correctness_csv="data/jlens/evaluations/model_correctness.csv",
            hf_model_name=name,
            layers=layers,
            readout_max_seq_len=512,
            items_spec="fit:0",
        )
        if len(fit) != 80 or {(i.eval_slug, i.name) for i in fit} & {
            (i.eval_slug, i.name) for i in items
        }:
            raise RuntimeError("unexpected 27B fit split")
        options = [
            (v, b)
            for v in ["identity", "tuned", "increment"]
            for b in [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]
            if b or v == "identity"
        ]
        labels = {f"{v}_{b}": (v, b) for v, b in options}
        family = {
            key: HybridReadout(compact, methods["Tuned"], v, b)
            for key, (v, b) in labels.items()
        }
        dev = ReadoutEvalRunner(
            model, family, layers=layers, max_seq_len=512, excluded_token_ids=ex
        ).run(fit)
        dev.to_csv(dest / "hybrid-fit-ranks.csv.gz", index=False)
        scores = pass_at_k_over_layers(dev, [10])
        scores.to_csv(dest / "hybrid-fit-scores.csv", index=False)
        macro = scores.query('eval=="macro"').set_index("lens").pass_at_k
        chosen = min(
            labels,
            key=lambda key: (
                -macro[key],
                abs(labels[key][1]),
                ["identity", "tuned", "increment"].index(labels[key][0]),
                labels[key][1] < 0,
            ),
        )
        with lockpath.open("x") as file:
            json.dump(
                {
                    "choice": labels[chosen],
                    "fit_items": [[i.eval_slug, i.name] for i in fit],
                },
                file,
                indent=2,
            )
        del family, dev
    v, b = json.loads(lockpath.read_text())["choice"]
    methods["Hybrid"] = HybridReadout(compact, methods["Tuned"], v, b)
    ranks = ReadoutEvalRunner(
        model, methods, layers=layers, max_seq_len=512, excluded_token_ids=ex
    ).run(items)
    adjusted = summarize(
        ranks[ranks.lens.isin(["Jpp", "Hybrid"])],
        references=["Jpp"],
        confidence=1 - 0.05 / 4,
    )
    adjusted.to_csv(dest / "hybrid-project-adjusted.csv", index=False)
    ranks.to_csv(dest / "held-out-ranks.csv.gz", index=False)
    table = summarize(ranks, references=["Jpp", "Tuned", "logit"])
    table.to_csv(dest / "summary.csv", index=False)
    with open(pp, "rb") as file:
        lens_hash = hashlib.file_digest(file, "sha256").hexdigest()
    (dest / "result.json").write_text(
        json.dumps(
            {
                **metadata(name, model, start, a),
                "n_items": len(items),
                "excluded": len(ex),
                "gpu_count": count,
                "host_weight_offload": a.cpu_offload,
                "released_lens_repo_revision": "237dab6ea0e611d964bf407f13ba1655f1a6ae43",
                "lens_sha256": lens_hash,
                "layers": layers,
                "scores": table.query(
                    'eval=="macro" and k==10 and weighting=="item" and reference==""'
                ).to_dict("records"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    with staged_dispatch():
        main()
