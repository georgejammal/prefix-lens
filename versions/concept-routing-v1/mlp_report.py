"""Analyze paired marginal MLP removal without fitting or selecting any new heads."""

import json
import sys

import numpy as np

from report import DEST, OUT, TASKS, audit, write


def summarize(name):
    folder = DEST if name == "olmo" else DEST / "qwen"
    base = folder / "mlp-ablation"
    manifest = (
        (OUT / "context-components-v1/olmo/manifest.json")
        if name == "olmo"
        else folder / "manifest.json"
    )
    meta = json.loads(manifest.read_text())
    audit(name, meta)
    cases = meta["test"]
    plan = json.loads((folder / "plan.json").read_text())
    reference = json.loads((folder / "checks.json").read_text())
    order = [
        plan["blocks"].index(j) * plan["heads"] + a
        for j, a in plan["fixed_heads"]["fixed_mix"]
    ]
    assert len(order) == len(set(order)) == 64
    signatures = set()
    changes = flips = diff_ranks = 0
    hit = []
    detail = []
    strict = []
    src_ids = {
        t for case in meta["dev"] for ids in case["labels"].values() for t in ids
    }
    src_text = {t.casefold() for case in meta["dev"] for t in case["labels"]}
    # Nested cutoffs refer to the same ordered lists from the original fit.
    budgets = np.array([16, 31, 32, 63, 64])
    for i, case in enumerate(cases):
        with (
            np.load(base / f"{i:03d}.npz") as z,
            np.load(folder / "eval" / f"{i:03d}.npz") as old,
        ):
            assert (
                str(z["source_signature"])
                == str(old["signature"])
                == reference["run_sig"]
            )
            signatures.add(str(z["signature"]))
            assert z["min_cos"].min() > 0.98
            assert (i, case["task"], case["item"], list(case["labels"])) == (
                int(z["index"]),
                str(z["task"]),
                str(z["item"]),
                list(z["targets"]),
            )
            assert z["head_ids"].tolist() == old["id_fixed_mix"].tolist() == order
            no, yes = z["no_delta"], z["with_delta"]
            prev = old["fixed_mix"]
            assert (
                no.shape == yes.shape == prev.shape == (64, len(case["labels"]))
                and min(no.min(), yes.min()) >= 1
            )
            assert (prev != yes).sum() == int(z["count_rank_changes"])
            diff_ranks += int((prev != yes).sum())
            changes += int(((prev <= 10) != (yes <= 10)).sum())
            flips += int(((prev.min(0) <= 10) != (yes.min(0) <= 10)).sum())
            cover = (
                np.stack(
                    [np.minimum.accumulate(r, axis=0)[budgets - 1] for r in (no, yes)],
                    2,
                )
                <= 10
            )
            hit.append(cover)
            flags = []
            for j, (word, ids) in enumerate(case["labels"].items()):
                a, b = map(int, (no[:, j].min(), yes[:, j].min()))
                clean = not set(ids).intersection(case["ids"])
                novel = (
                    clean
                    and not set(ids).intersection(src_ids)
                    and word.casefold() not in src_text
                )
                flags.append([True, clean, novel])
                detail.append(
                    {
                        "model": name,
                        "index": i,
                        "item": case["item"],
                        "task": case["task"],
                        "concept": word,
                        "no_delta_rank": a,
                        "with_delta_rank": b,
                        "change": int(b <= 10) - int(a <= 10),
                        "no_visible_target_id": int(clean),
                        "also_absent_from_fit": int(novel),
                    }
                )
            strict.append(np.asarray(flags))
    assert len(signatures) == 1
    print(
        name,
        len(cases),
        "prompts",
        len(detail),
        "targets. Replay rank changes / list hit changes / final hit changes:",
        diff_ranks,
        changes,
        flips,
    )
    checks = {
        "model": name,
        "signature": signatures.pop(),
        "source": reference["run_sig"],
        "prompts": len(cases),
        "targets": len(detail),
        "rank_differences": diff_ranks,
        "list_hit_differences": changes,
        "final_hit_differences": flips,
    }
    rows = []
    for s, scope in enumerate(
        ("all", "absent_from_prefix", "absent_from_prefix_and_fit")
    ):
        groups = {}
        results = {}
        bootstrap = {}
        task_cov = {}
        rng = np.random.default_rng(20261214)
        for task in TASKS:
            cov = [
                a[:, f[:, s], :]
                for case, a, f in zip(cases, hit, strict)
                if case["task"] == task and f[:, s].any()
            ]
            arr = np.stack([v.mean(1) for v in cov])
            results[task] = arr.mean(0) * 100
            task_cov[task] = np.concatenate(cov, axis=1)
            groups[task] = len(arr)
            draws = rng.multinomial(
                len(arr), np.full(len(arr), 1 / len(arr)), size=10000
            )
            bootstrap[task] = (draws @ (arr[:, :, 1] - arr[:, :, 0])) * (100 / len(arr))
        results["macro"] = np.mean(list(results.values()), axis=0)
        bootstrap["macro"] = np.mean(list(bootstrap.values()), axis=0)
        groups["macro"] = sum(groups.values())
        task_cov["macro"] = np.concatenate(list(task_cov.values()), axis=1)
        for bi, nb in enumerate(budgets):
            for t in ["macro", *TASKS]:
                if s != 0 and nb != 64:
                    continue
                a, b = task_cov[t][bi].T
                w, z = results[t][bi]
                lo, hi = np.quantile(bootstrap[t][:, bi], [0.025, 0.975])
                row = {
                    "model": name,
                    "subset": scope,
                    "budget": int(nb),
                    "task": t,
                    "prompts": groups[t],
                    "targets": len(a),
                    "no_delta_hits": int(a.sum()),
                    "with_delta_hits": int(b.sum()),
                    "no_delta_recall10": w,
                    "with_delta_recall10": z,
                    "delta_pp": z - w,
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "gained": int((~a & b).sum()),
                    "lost": int((a & ~b).sum()),
                }
                rows.append(row)
                if t == "macro" or (nb == 64 and s == 0):
                    print(
                        scope,
                        nb,
                        t,
                        *[round(v, 3) for v in (w, z, z - w, lo, hi)],
                        row["gained"],
                        row["lost"],
                    )
    write(base / "scores.csv", rows)
    write(base / "target-ranks.csv", detail)
    (base / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    return rows, detail


if __name__ == "__main__":
    out = [summarize(m) for m in sys.argv[1:] or ("olmo", "qwen")]
    if len(out) == 2:
        write(DEST / "mlp-ablation.csv", out[0][0] + out[1][0])
        write(DEST / "mlp-ablation-targets.csv", out[0][1] + out[1][1])
