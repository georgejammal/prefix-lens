"""Recompute Recall@10 from ranks and preserve paired prompt outcomes."""

import sys, json, csv, hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs"
TASKS = ("multihop", "multilingual", "typo", "association", "poetry")
PREVIOUS = OUT / "concept-routing-v1"


def load(p):
    return json.loads(p.read_text())


def write(p, rows):
    if not rows:
        return
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ranks(folder, meta, fit, split):
    n = fit["projections"]["jpp"]
    for i, c in enumerate(meta["sets"][split]):
        with np.load(folder / "eval" / f"{split}-{i:03d}.npz") as z:
            assert (
                int(z["index"]),
                str(z["signature"]),
                str(z["item"]),
                str(z["task"]),
                z["targets"].tolist(),
            ) == (i, fit["signature"], c["item"], c["task"], list(c["labels"]))
            assert (
                float(z["min_cos"]) > 0.98
                and 0 <= int(z["coverage"]) <= len(c["ids"]) - 1
            )
            data = {}
            for k, count in fit["projections"].items():
                x = z[k]
                assert (
                    x.shape == (count, len(c["labels"]))
                    and x.min() >= 1
                    and count <= 100
                )
                for b in sorted({31, n, count}):
                    if b <= count and (k != "jpp" or b == count):
                        data[f"{k}-{b}"] = x[:b].min(0)
            for k in fit["projections"]:
                ids = np.arange(1, 8) * ((n + 1) // 8) if k == "jpp" else np.arange(7)
                data[f"{k}-7"] = z[k][ids].min(0)
            yield c, data, int(z["coverage"]), float(z["min_cos"])


def compare(name, folder, meta, fit):
    prev = PREVIOUS if name == "olmo" else PREVIOUS / "qwen"
    ref = load(OUT / "figure1-all-v1" / name / "cohort.json")
    original = load(
        OUT / "context-components-v1/olmo/manifest.json"
        if name == "olmo"
        else prev / "manifest.json"
    )
    assert set(meta["mask"]) == set(ref["mask"])
    assert (
        meta["sets"]["dev"] == original["dev"]
        and meta["sets"]["test"] == original["test"]
    )
    assert meta["heads"] == load(prev / "plan.json")["fixed_heads"]["fixed_mix"]
    n = fit["projections"]["jpp"]
    train = [c for k in ["dev", "fit", "same_fit"] for c in meta["sets"][k]]
    trainids = {t for c in train for v in c["labels"].values() for t in v}
    traintxt = {
        s.casefold()
        for c in train
        for s in (c["labels"] if "gold" not in c else [c["gold"], c["foil"]])
    }
    rows = []
    records = []
    coverage = prefix = 0
    checks = []
    for i, (c, r, cov, ck) in enumerate(ranks(folder, meta, fit, "test")):
        checks.append(ck)
        coverage += cov
        prefix += len(c["ids"]) - 1
        assert c["ids"] == ref["ids"][i] and c["labels"] == ref["targets"][i]
        with (
            np.load(prev / "mlp-ablation" / f"{i:03d}.npz") as z,
            np.load(prev / "eval" / f"{i:03d}.npz") as old,
        ):
            assert (
                c["item"] == str(z["item"]) == str(old["item"])
                and z["targets"].tolist()
                == list(c["labels"])
                == old["targets"].tolist()
            )
            r["priorMLP-64"] = z["with_delta"].min(0)
            r["priorBase-64"] = z["no_delta"].min(0)
            r["priorJPP-" + str(n)] = old["mapped_state"].min(0)
        arms = list(r)
        outcome = np.stack(list(r.values()), 1)
        masks = []
        for k, (target, ids) in enumerate(c["labels"].items()):
            clean = not set(ids).intersection(c["ids"])
            unseen = (
                clean
                and not set(ids).intersection(trainids)
                and target.casefold() not in traintxt
            )
            masks.append([True, clean, unseen])
            rows.append(
                dict(
                    index=i,
                    task=c["task"],
                    item=c["item"],
                    target=target,
                    no_visible_id=clean,
                    also_unseen=unseen,
                    **{a: int(v[k]) for a, v in r.items()},
                )
            )
        records.append((c["task"], outcome <= 10, np.asarray(masks)))
    assert len(records) == len(original["test"]) == len(ref["ids"])
    write(folder / "target_ranks.csv", rows)
    summary = []
    qualify = []
    rng = np.random.default_rng(20261214)
    for idx, subset in enumerate(["full", "absent", "unseen"]):
        bytask, boot = [], np.zeros((10000, len(arms)))
        hits = []
        prompts = 0
        for task in TASKS:
            items = [
                h[f[:, idx]] for t, h, f in records if task == t and f[:, idx].any()
            ]
            if not items:
                break
            X = np.stack([h.mean(0) for h in items])
            prompts += len(X)
            bytask.append(X.mean(0) * 100)
            hits.extend(items)
            boot += 20 * (
                rng.multinomial(len(X), np.full(len(X), 1 / len(X)), size=len(boot))
                @ X
                / len(X)
            )
        if len(bytask) < 5:
            continue
        H = np.concatenate(hits)
        mean = np.mean(bytask, 0)
        for j, arm in enumerate(arms):
            reader, budget = arm.rsplit("-", 1)
            rec = dict(
                subset=subset,
                reader=reader,
                projections=int(budget),
                prompts=prompts,
                targets=len(H),
                hits=int(H[:, j].sum()),
                macro=float(mean[j]),
                **dict(zip(TASKS, np.array(bytask)[:, j])),
            )
            for cmp, label in [
                ("jpp-" + str(n), "jpp"),
                ("base-64", "base"),
                ("priorMLP-64", "mlp"),
            ]:
                ix = arms.index(cmp)
                rec[label + "_diff"] = float(mean[j] - mean[ix])
                rec[label + "_lo"], rec[label + "_hi"] = np.quantile(
                    boot[:, j] - boot[:, ix], [0.025, 0.975]
                )
                rec[label + "_gain"] = int((H[:, j] & ~H[:, ix]).sum())
                rec[label + "_loss"] = int((~H[:, j] & H[:, ix]).sum())
            if (
                idx == 0
                and budget == "64"
                and reader in fit["projections"]
                and reader not in ("base", "jpp")
                and rec["jpp_diff"] >= 10
                and rec["jpp_lo"] > 0
            ):
                qualify.append(reader)
            if idx == 0:
                print(
                    f"{arm:20} {mean[j]:6.2f} {rec['jpp_diff']:+6.2f} [{rec['jpp_lo']:+.2f},{rec['jpp_hi']:+.2f}]"
                )
            summary.append(rec)
    write(folder / "general.csv", summary)
    return dict(
        qualified=qualify,
        minimum_cosine=min(checks),
        prefix_tokens=prefix,
        with_means=coverage,
        signature=fit["signature"],
    )


def controls(name, folder, meta, fit):
    summary, detail = [], []
    for split in ["official", "contrast", "same_test"]:
        ds = list(ranks(folder, meta, fit, split))
        for task in dict.fromkeys(c["task"] for c, _, _, _ in ds):
            items = [(c, r) for c, r, _, _ in ds if c["task"] == task]
            if split != "official":
                for (a, _), (b, _) in zip(items[::2], items[1::2], strict=True):
                    assert a["gold"] == b["foil"] and a["foil"] == b["gold"]
                    if split == "same_test":
                        assert a["answer"] == b["answer"]
            for arm in items[0][1]:
                for kind in (
                    ["aliases", "literal"] if split == "official" else ["matched"]
                ):
                    pairs = []
                    for c, r in items:
                        d = dict(zip(c["labels"], map(int, r[arm])))
                        if kind == "literal" and not c.get("literal", True):
                            continue
                        a, b = (
                            (d["accepted"], d.get("alt"))
                            if kind == "aliases"
                            else (d["y"], d.get("foil"))
                        )
                        if c.get("no_foil", False):
                            b = None
                        pairs.append((a, b))
                        detail.append(
                            dict(
                                group=split,
                                task=task,
                                arm=arm,
                                kind=kind,
                                item=c["item"],
                                target=c["gold"],
                                foil=c["foil"],
                                answer=c["answer"],
                                target_rank=a,
                                foil_rank=b,
                                win10=None if b is None else int(a <= 10 and a <= b),
                            )
                        )
                    if not pairs:
                        continue
                    # A missing single-token decoy is unscorable, never an automatic win.
                    # For rank comparisons we keep only complete target/decoy pairs.
                    dual = [(a, b) for a, b in pairs if b is not None]
                    nums = dict(
                        split=split,
                        task=task,
                        arm=arm,
                        kind=kind,
                        total=len(pairs),
                        hit=sum(a <= 10 for a, b in pairs),
                        both_scorable=len(dual),
                        target_hit_matched=sum(a <= 10 for a, b in dual),
                        foil_hit=sum(b <= 10 for a, b in dual),
                        only_target=sum(a <= 10 < b for a, b in dual),
                        # Equal best ranks count as wins, even if attained on different lists.
                        # win10 also requires a top-ten target. Keep the strict count for audit.
                        prefer=sum(a <= b for a, b in dual),
                        strict_win10=sum(a <= 10 and a < b for a, b in dual),
                        win10=sum(a <= 10 and a <= b for a, b in dual),
                        win_both10=sum(a <= b <= 10 for a, b in dual),
                        tie10=sum(a == b <= 10 for a, b in dual),
                        lose_both10=sum(b < a <= 10 for a, b in dual),
                        pairs="",
                        switched="",
                        switched_in10="",
                        strict_switched_in10="",
                    )
                    if split != "official":
                        assert len(pairs) == len(dual)
                        a, b = np.array(pairs).T
                        nums.update(
                            pairs=len(pairs) // 2,
                            switched=int((a <= b).reshape(-1, 2).all(1).sum()),
                            switched_in10=int(
                                ((a <= b) & (a <= 10)).reshape(-1, 2).all(1).sum()
                            ),
                            strict_switched_in10=int(
                                ((a < b) & (a <= 10)).reshape(-1, 2).all(1).sum()
                            ),
                        )
                    assert nums["win10"] == nums["only_target"] + nums["win_both10"]
                    assert (
                        nums["target_hit_matched"]
                        == nums["win10"] + nums["lose_both10"]
                    )
                    assert nums["win10"] == nums["strict_win10"] + nums["tie10"]
                    summary.append(nums)
    write(folder / "controls.csv", summary)
    write(folder / "control_ranks.csv", detail)


def run(name):
    folder = OUT / HERE.name / name
    meta = load(folder / "manifest.json")
    fit = load(folder / "fit.json")
    sig = hashlib.sha256(
        b"".join(
            f.read_bytes()
            for f in [
                HERE / "binding.py",
                HERE / "implicit.py",
                HERE / "contextual.py",
                HERE / "learners.py",
                HERE / "fit_readers.py",
                folder / "manifest.json",
            ]
        )
    ).hexdigest()
    assert (
        sig == fit["signature"] == load(folder / "done.json")["signature"]
        and fit["features"] == meta["signature"]
    )
    assert fit["selection_projections"] == 0 and max(fit["projections"].values()) <= 100
    audit = compare(name, folder, meta, fit)
    controls(name, folder, meta, fit)
    print(audit)
    (folder / "audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "olmo")
