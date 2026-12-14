"""Validate and summarize complete paired experiments. No inference is performed here."""

from collections import defaultdict
import csv
import io
import json
import tarfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/live-kv-v1"
BUDGETS = (7, 50, 100, 150, 200, 300, 500, 750, 1000)
MODELS = ("qwen", "olmo")


def write(name, rows):
    path = OUT / (name + ".csv")
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def cases(kind):
    return json.loads(
        (ROOT / "work/readout-ablation-v2" / (kind + ".json")).read_text()
    )


def timing_ids(items):
    ids = []
    for task in sorted({c["task"] for c in items}):
        group = [i for i, c in enumerate(items) if c["task"] == task]
        ids.extend([group[0], group[len(group) // 2]])
    return ids


def estimates(kind):
    # Dense matrix/conv multiply-adds and QK/AV. Pointwise ops and recurrent updates excluded.
    if kind == "qwen":
        d, w, v, n = 5120, 6144, 248320, 63
        blocks = list(range(3, 63, 4))
        mlp = 3 * d * 17408
        full = 3 * d * w + 2 * d * 1024
        linear = d * (2 * 2048 + 3 * 6144 + 2 * 48) + 4 * (2 * 2048 + 6144)
        params = 64 * mlp + 16 * full + 48 * linear
    else:
        d, w, v, n = 4096, 4096, 100278, 31
        blocks = list(range(31))
        params = 32 * (3 * d * 11008 + 4 * d * d)
    items = cases(kind)
    results = []
    for b in (0, *BUDGETS):
        costs = []
        for i in timing_ids(items):
            length = items[i]["length"]
            shape = (n, len(blocks), length - 1)
            pool = int(np.prod(shape))
            order = np.random.default_rng(2026121207 + i).choice(
                pool, min(pool, 10000), replace=False
            )
            a, k, t = np.unravel_index(order[: max(0, b - 7)], shape)
            ncurrent = len(set(a) | {(n + 1) * j // 8 for j in range(1, 8)}) if b else 0
            writes = len(set(zip(k, t)))
            base = 2 * (params + d * v) + 4 * w * length * (
                16 if kind == "qwen" else 32
            )
            costs.append(
                [
                    base,
                    2 * w * length * len(set(k)),
                    2 * d * w * writes,
                    2 * d * d * (ncurrent + writes),
                    2 * d * v * b,
                ]
            )
        base, score, proj, jac, head = np.mean(costs, axis=0) / 1e9
        for arm in ("logit", "jpp") if b else ("normal",):
            extra = score + proj + head + (jac if arm == "jpp" else 0.0)
            results.append(
                dict(
                    model=kind,
                    arm=arm,
                    lists=b,
                    normal_gflops=base,
                    extra_gflops=extra,
                    total_gflops=base + extra,
                    extra_vs_normal_pct=100 * extra / base,
                    qk=score,
                    output_projection=proj,
                    jacobian=jac if arm == "jpp" else 0.0,
                    vocabulary=head,
                )
            )
    return results


def durations(kind, folder):
    records = defaultdict(list)
    jobs = set()
    for i in timing_ids(cases(kind)):
        for rep in range(3):
            data = json.loads((folder / f"{i:03d}-{rep}.json").read_text())
            jobs.add((tuple(data["hardware"]), data["job"]))
            assert data["index"] == i and data["repeat"] == rep
            assert len({row["token"] for row in data["rows"]}) == 1
            assert len(data["rows"]) == 19
            for row in data["rows"]:
                records[row["arm"], row["budget"]].append(row)
    normal = np.array([x["ms"] for x in records["normal", 0]])
    jpp = np.array([x["ms"] for x in records["jpp", 7]])
    rows = []
    for r in estimates(kind):
        key = (r["arm"], r["lists"])
        measurements = records[key]
        ms = np.array([x["ms"] for x in measurements])
        assert len(ms) == 30 and np.isfinite(ms).all() and ms.min() > 0
        if key[1]:
            flops = (
                np.mean(
                    [
                        sum(
                            f["flops"][k]
                            for k in ("qk", "output", "transport", "vocab")
                        )
                        for f in measurements
                    ]
                )
                / 1e9
            )
            assert abs(flops - r["extra_gflops"]) < 0.001, (flops, r)
        rows.append(
            dict(
                **r,
                mean_ms=ms.mean(),
                median_ms=np.median(ms),
                mean_added_ms=(ms - normal).mean(),
                median_added_ms=np.median(ms - normal),
                overhead_pct=100 * (ms.mean() / normal.mean() - 1),
                mean_vs_jpp7_ms=(ms - jpp).mean(),
                gpu=str(sorted(jobs)),
            )
        )
    write(kind + "-latency", rows)


def recall(kind, folder):
    records = defaultdict(list)
    for i, c in enumerate(cases(kind)):
        with np.load(folder / f"{i:03d}.npz") as z:
            assert (
                int(z["index"]) == i
                and str(z["item"]) == c["item"]
                and str(z["task"]) == c["task"]
            )
            assert len(np.unique(z["coords"], axis=0)) == 993
            for a in ("jpp", "logit"):
                ranks = z[a + "_ranks"]
                assert ranks.shape == (1000, len(z["labels"])) and z[
                    a + "_top10"
                ].shape == (1000, 10)
                records[a, c["task"]].append(
                    np.stack([ranks[:b].min(0) <= 10 for b in BUDGETS])
                )
    rows = []
    for a in ("jpp", "logit"):
        by = []
        counts = []
        for arm, t in sorted(records):
            if arm != a:
                continue
            rec = records[a, t]
            scores = np.mean([r.mean(1) for r in rec], 0)
            hits = np.sum([r.sum(1) for r in rec], 0)
            by.append(scores)
            counts.append(hits)
            for b, s, h in zip(BUDGETS, scores, hits):
                rows.append(
                    dict(model=kind, arm=a, task=t, lists=b, recall10=100 * s, hits=h)
                )
        assert len(by) == 5
        for b, s, h in zip(BUDGETS, np.mean(by, 0), np.sum(counts, 0)):
            rows.append(
                dict(model=kind, arm=a, task="macro", lists=b, recall10=100 * s, hits=h)
            )
    write(kind + "-recall", rows)


def swaps(kind, folder):
    records = defaultdict(list)
    for i in range(90):
        data = json.loads((folder / f"{i:03d}.json").read_text())
        assert data["index"] == i
        for r in data["rows"]:
            if r["variant"] == "main":
                records[r["arm"], r["method"], r["first"], r["scale"]].append((i, r))
    assert len(records) == 48
    rows = []
    for key, group in sorted(records.items()):
        arm, method, first, strength = key
        eligible = [r for i, r in group if r["before"] == 1]
        five = [r for r in eligible if r["prior"] > 5]
        assert len(set(i for i, _ in group)) == len(group)
        rows.append(
            dict(
                model=kind,
                arm=arm,
                method=method,
                first_position=first,
                scale=strength,
                eligible1=len(eligible),
                hits1=sum(r["rank"] == 1 for r in eligible),
                eligible5=len(five),
                hits5=sum(r["rank"] <= 5 for r in five),
            )
        )
    write(kind + "-swap", rows)


def suppression(kind, folder):
    records = defaultdict(list)
    for i in range(440):
        d = json.loads((folder / f"{i:03d}.json").read_text())
        plan = np.asarray(d["plan"])
        assert plan.shape == (1000, 4) and d["index"] == i and len(d["rows"]) == 8
        assert np.all((plan[:, 2] <= plan[:, 0]) & (plan[:, 3] < plan[:, 1]))
        for row in d["rows"]:
            for field in ("ranks", "ablated"):
                if field not in row:
                    continue
                ranks = np.array(row[field])
                for layer in np.unique(plan[:, 0]):
                    for method in ("vanilla", "kv"):
                        match = plan[:, 0] == layer
                        if method == "vanilla":
                            match &= plan[:, 2] < 0
                        records[
                            row["arm"], row["condition"], field, method, layer
                        ].append(ranks[match].min())
    rows = []
    for (arm, condition, field, method, layer), values in sorted(records.items()):
        assert len(values) == 440
        x = np.asarray(values)
        rows.append(
            dict(
                model=kind,
                arm=arm,
                condition=condition,
                pass_type=field,
                method=method,
                layer=layer,
                n=len(x),
                hit1_pct=100 * np.mean(x <= 1),
                hit10_pct=100 * np.mean(x <= 10),
                mean_reciprocal_rank=np.mean(1 / x),
            )
        )
    write(kind + "-suppression", rows)


def compare_offline():
    archive = OUT.parent / "qwen-kv1000-v1/uniform-kv-predictions.tar.gz"
    if not archive.exists():
        archive = archive.with_suffix(".gz.part")
    totals = defaultdict(lambda: np.zeros(4, dtype=int))
    with tarfile.open(archive) as old:
        for i, c in enumerate(cases("qwen")):
            fp = old.extractfile(f"prompts/{i:03d}.npz")
            with (
                np.load(io.BytesIO(fp.read())) as saved,
                np.load(OUT / "qwen/readout" / f"{i:03d}.npz") as live,
            ):
                assert np.array_equal(saved["keys"][7:], live["coords"])
                assert saved["targets"].tolist() == live["labels"].tolist()
                assert str(saved["item"]) == c["item"]
                past = saved["hits"]
                current = live["jpp_ranks"] <= 10
                for b in BUDGETS:
                    a = past[:b].any(0)
                    z = current[:b].any(0)
                    totals[b] += np.array(
                        [(a & z).sum(), (a & ~z).sum(), (~a & z).sum(), (~a & ~z).sum()]
                    )
    write(
        "qwen-offline-vs-live",
        [
            dict(lists=b, both=x[0], offline_only=x[1], live_only=x[2], neither=x[3])
            for b, x in totals.items()
        ],
    )


def comparisons():
    merged = []
    for m in MODELS:
        with (OUT / (m + "-recall.csv")).open() as f:
            recall = {
                (r["arm"], r["lists"]): float(r["recall10"])
                for r in csv.DictReader(f)
                if r["task"] == "macro"
            }
        with (OUT / (m + "-latency.csv")).open() as f:
            rows = list(csv.DictReader(f))
        baseline = next(r for r in rows if r["arm"] == "jpp" and r["lists"] == "7")
        jpp_flops = float(baseline["extra_gflops"])
        for r in rows:
            score = recall.get((r["arm"], r["lists"]))
            row = dict(
                model=m,
                lens=r["arm"],
                lists=int(r["lists"]),
                macro_recall10_pct=round(score, 3) if score is not None else "",
            )
            for key in (
                "mean_ms",
                "median_ms",
                "mean_added_ms",
                "median_added_ms",
                "overhead_pct",
                "mean_vs_jpp7_ms",
                "total_gflops",
                "extra_gflops",
            ):
                row[key] = round(float(r[key]), 3)
            row["gflops_vs_jpp7"] = round(float(r["extra_gflops"]) - jpp_flops, 3)
            merged.append(row)
    write("live-comparison", merged)


if __name__ == "__main__":
    write("estimated-flops", [r for m in MODELS for r in estimates(m)])
    for kind in MODELS:
        for name, fn in (
            ("latency", durations),
            ("readout", recall),
            ("suppression", suppression),
            ("swap", swaps),
        ):
            folder = OUT / kind / name
            if folder.is_dir():
                fn(kind, folder)
                print("verified", kind, name)
    if (OUT / "qwen/readout").is_dir():
        compare_offline()
    if all((OUT / (m + "-latency.csv")).exists() for m in MODELS):
        comparisons()
