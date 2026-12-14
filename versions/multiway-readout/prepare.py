"""Transport each residual once, preserving the original single-position controls."""

import hashlib
import json
import torch
from huggingface_hub import hf_hub_download
from workspace_lens.utils import load_lens_file
from depth_common import ROOT, BANK

DATA = ROOT / "artifacts/multiway-v1"
RUN = ROOT / "prompt-selected-run"
OUT = ROOT / "results/multiway-v1"
LAYERS = 63
LAGS = (0, 1, 2, 4)


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    (DATA / "transported").mkdir(exist_ok=True)
    source = hf_hub_download(
        "koayon/jpp-lenses",
        "qwen3.6-27b/lens.pt",
        revision="237dab6ea0e611d964bf407f13ba1655f1a6ae43",
        local_files_only=True,
    )
    lens = load_lens_file(source, hf_model_name="Qwen/Qwen3.6-27B")
    keys = json.loads((RUN / "cache-index.json").read_text())
    visible = (RUN / "visible-prompts.json").read_bytes()
    assert (DATA / "capture.done").read_text() == hashlib.sha256(visible).hexdigest()
    expected = json.loads(visible)
    all_uids = []
    center = torch.zeros((63, 4, 5120), dtype=torch.float64)
    for cohort, prefix in [("fit", "fit"), ("released", "eval"), ("fresh", "fresh")]:
        paths = sorted(
            (DATA if cohort == "fresh" else ROOT / "artifacts/hessian-all-v1").glob(
                prefix + "-*.pt"
            )
        )
        ix = {tuple(k): uid for uid, k in keys.get(cohort, {}).items()}
        for path in paths:
            obj = torch.load(path, map_location="cpu", weights_only=True)
            if cohort == "fresh":
                uids = obj["uids"]
                assert obj["digest"] == hashlib.sha256(visible).hexdigest()
            else:
                uids = [ix[tuple(k)] for k in obj["keys"]]
            h = obj["h"][:63].float()
            assert h.shape == (63, len(uids), 4, 5120)
            if cohort == "released":
                base = torch.load(
                    BANK / path.name, map_location="cpu", weights_only=True
                )
                assert list(map(tuple, base["header"]["item_keys"])) == list(
                    map(tuple, obj["keys"])
                )
                frozen = torch.stack(
                    [base["residuals_L_dict_PN"][l] for l in range(63)]
                )
                assert (
                    torch.nn.functional.cosine_similarity(
                        frozen, h[:, :, 0], dim=-1
                    ).min()
                    > 0.99
                )
                h[:, :, 0] = frozen
            z = torch.stack(
                [lens.transport(x.cuda(), l).cpu() for l, x in enumerate(h)]
            )
            assert torch.isfinite(z).all()
            if cohort == "fit":
                center += z.sum(1, dtype=torch.float64)
            for i, uid in enumerate(uids):
                dest = DATA / "transported" / (uid + ".pt")
                tmp = dest.with_suffix(".tmp")
                torch.save(z[:, i].contiguous(), tmp)
                tmp.replace(dest)
            all_uids.extend(uids)
        print("Transported", cohort, flush=True)
    assert len(all_uids) == len(set(all_uids)) == 469 and set(all_uids) == {
        r["uid"] for v in expected.values() for r in v
    }
    torch.save((center / 80).float(), DATA / "fit-center.pt")
    (DATA / "transport.done").write_text(json.dumps(sorted(all_uids)))


if __name__ == "__main__":
    main()
