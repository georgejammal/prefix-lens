"""Materialize the released benchmark and the exact ordered upstream fit prompt pool."""

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import pyarrow.parquet as pq

REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
TASKS = ("multihop", "multilingual", "typo", "association", "poetry")
ROOT = Path(__file__).resolve().parents[1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("parquet", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    pool = []
    for batch in pq.ParquetFile(args.parquet).iter_batches(
        batch_size=1024, columns=["text"]
    ):
        pool.extend(
            text for text in batch.column(0).to_pylist() if len(text.strip()) >= 600
        )
        if len(pool) >= 1000:
            break
    assert len(pool) >= 1000
    pool = pool[:1000]
    prompts = args.out / "wikitext-prompts.json"
    prompts.write_text(json.dumps(pool, ensure_ascii=False))
    upstream = ROOT / "data/jlens"
    files = []
    with (args.out / "items.csv").open("w", newline="") as f:
        items = csv.writer(f)
        items.writerow(
            (
                "file",
                "task",
                "item_index",
                "item_name",
                "included_in_macro",
                "prompt_sha256",
            )
        )
        for path in sorted(upstream.rglob("*")):
            if path.suffix not in (".csv", ".json"):
                continue
            raw = path.read_bytes()
            entry = {"path": str(path.relative_to(ROOT)), "sha256": sha(raw)}
            if path.suffix == ".json":
                rows = json.loads(raw)["items"]
                task = path.stem.removeprefix("lens-eval-")
                entry.update(items=len(rows), macro=task in TASKS)
                for i, row in enumerate(rows):
                    prompt = row.get("prompt")
                    items.writerow(
                        (
                            entry["path"],
                            task,
                            i,
                            row.get("name"),
                            task in TASKS,
                            sha(prompt.encode()) if isinstance(prompt, str) else "",
                        )
                    )
            files.append(entry)
    manifest = {
        "upstream_commit": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
        "files": files,
        "evaluation_macro_raw_items": sum(f["items"] for f in files if f.get("macro")),
        "fit_data": {
            "hf_dataset": "Salesforce/wikitext",
            "config": "wikitext-103-raw-v1",
            "split": "train",
            "revision": REVISION,
            "shard": args.parquet.name,
            "parquet_sha256": sha(args.parquet.read_bytes()),
            "prompts_json_sha256": sha(prompts.read_bytes()),
            "router_count": 1000,
            "jacobian_count": 64,
            "first_64_prompt_sha256": [sha(s.encode()) for s in pool[:64]],
        },
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
