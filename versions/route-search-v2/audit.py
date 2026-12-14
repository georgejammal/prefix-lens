"""Offline checks for budget, leakage, identical baselines and prompt identity.
The compact archive created by this script contains predictions only.
"""

import numpy as np
from pathlib import Path
import json, sys, hashlib, csv

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/route-search-v2"
BENCH = ROOT / "work/blind-prefix-v1/benchmark"
PHASES = (
    "core",
    "final",
    "tree",
    "lexical",
    "hybrid",
    "adaptive",
    "surface",
    "contrast",
    "centroid",
    "learnedcue",
    "tangent",
    "ranker",
    "pursuit",
    "simple",
    "blend",
    "innovation",
    "fusion",
    "mass",
)
LEN = ("jpp", "logit")


def load(path):
    return json.loads(path.read_text())


def sha(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()


def verified(m, phase):
    folder = OUT / m / phase
    meta = load(folder / "complete.json")
    held = load(BENCH / (m + ".json"))
    frozen = load(folder / "frozen.json")
    assert meta["count"] == len(held) and meta["signature"] == sha(frozen)
    assert len(list((folder / "test").glob("*.npz"))) == len(held)
    return held, frozen, meta["signature"]


def core(f, config):
    for lens, names in config.items():
        for method, spec in names.items():
            k = lens + "__" + method + "__"
            raw = f[k + "raw"]
            assert raw.shape[1] == 10 and 7 <= len(raw) <= 200
            for rule in ("plain", "fixed", "unique", "coverage_unique"):
                if rule == "fixed" and spec["family"] == "cycle":
                    continue
                if rule == "coverage_unique" and spec["family"] == "trained":
                    continue
                key = k + rule
                if key not in f:
                    continue
                a = f[key]
                ix = f[key + "ix"].astype(int) if key + "ix" in f else np.arange(len(a))
                assert ix.shape == (len(a),) and min(ix) >= 0 and max(ix) < len(raw)
                assert np.array_equal(ix[:7], np.arange(7))
                if rule.endswith("unique"):
                    ranks = f[key + "rank"]
                    assert (ranks >= 1).all() and (ranks[:7] == np.arange(1, 11)).all()
                    assert (np.diff(ranks, axis=1) > 0).all()
                    assert (ranks.max(1) <= 10 * (np.arange(len(a)) + 1)).all()
                    assert (
                        len(np.unique(a)) == len(np.unique(a[:7])) + (len(a) - 7) * 10
                    )
                    known = ranks <= 10
                    witness = raw[ix[:, None], np.minimum(10, ranks) - 1]
                    assert np.array_equal(a[known], witness[known])
                else:
                    assert np.array_equal(a, raw[ix])
                if rule in ("fixed", "unique") and spec["family"] != "trained":
                    # These fixed orders use only their first 100 source vectors.
                    cost = min(100, len(raw))
                else:
                    cost = len(raw)
                yield f"{lens}.{method}.{rule}", a, cost


def final(f, config):
    for lens, settings in config.items():
        for name, row in settings.items():
            k = lens + "__" + name + "__"
            a = f[k + "output"]
            ix = f[k + "selection"]
            budget = int(f[k + "budget"])
            assert min(ix) >= 0 and max(ix) < budget and len(set(ix)) == len(ix)
            if "conditional" in name:
                assert len(np.unique(a)) == 930 + len(np.unique(a[:7]))
            yield f"{lens}.final.{name}", a, budget


def tree(f, config):
    for lens, row in config.items():
        assert f[lens + "__raw"].shape == (200, 10)
        for name in row["settings"]:
            a = f[lens + "__" + name]
            if "unique" in name:
                assert len(np.unique(a)) == 930 + len(np.unique(a[:7]))
            yield f"{lens}.tree.{name}", a, 200


def lexical(f, config, phase="lexical"):
    for lens, row in config.items():
        for key, a in zip(f[lens + "_names"].tolist(), f[lens + "_ids"], strict=True):
            assert int(f["cost"]) == 100 + int(phase == "hybrid") + len(f["tokens"]) * 2
            if "unique" in key:
                assert len(np.unique(a)) == 930 + len(np.unique(a[:7]))
            yield f"{lens}.{phase}.{key}", a, int(f["cost"])


def adaptive(f, config):
    for l, options in config.items():
        for k in options:
            p = l + "__" + k + "__"
            selected = f[p + "selection"]
            raw = f[p + "raw"]
            t = f[p + "trace"]
            assert (
                len(set(selected)) == 100
                and raw.shape == (199, 10)
                and t.shape == (192, 7)
            )
            assert t[:, 0].min() >= 0 and t[:, 0].max() < len(f["tokens"]) - 1
            assert np.array_equal(raw[selected], f[p + "plain"])
            for rule in ["plain", "unique"]:
                a = f[p + rule]
                if rule == "unique":
                    assert len(np.unique(a)) == 930 + len(np.unique(a[:7]))
                yield f"{l}.adaptive.{k}.{rule}", a, 199


def surface(f, config, groups):
    for lens, policies in config.items():
        for method, spec in policies.items():
            for policy, pair in spec["policies"].items():
                p = f"{lens}__{method}__{policy}__"
                cost = int(f[p + "cost"])
                assert cost == len(f[lens + "__" + method + "__trace"]) + (
                    0 if policy == "uncued" else 2 * len(f["tokens"])
                )
                for rule in ["word", "id"]:
                    a = f[p + rule]
                    seen = groups[a] if rule == "word" else a
                    assert len(np.unique(seen)) == 930 + len(np.unique(seen[:7]))
                    yield f"{lens}.surface.{method}.{policy}.{rule}", a, cost


def contrast(f, config):
    for l, choices in config.items():
        trace = f[l + "__trace"]
        assert trace.shape == (200, 5)
        for name in choices:
            p = l + "__" + name + "__"
            idx = f[p + "selection"]
            assert len(set(idx)) == 100 and min(idx) >= 0 and max(idx) < 200
            assert np.array_equal(f[p + "raw"][idx], f[p + "plain"])
            for rule in ("plain", "unique"):
                a = f[p + rule]
                if rule == "unique":
                    assert len(np.unique(a)) == 930 + len(np.unique(a[:7]))
                yield f"{l}.contrast.{name}.{rule}", a, 200


def centroid(f, config, groups, m):
    for lens, policies in config.items():
        for name, settings in policies.items():
            assert list(settings) == ["winner"]
            a = f[lens + "__" + name + "__winner"]
            assert a.shape == (100, 10)
            seen = groups[a]
            assert len(np.unique(seen)) == 930 + len(np.unique(seen[:7]))
            budget = {
                "seven": 7,
                "cue_only": 7,
                "current": 63 if m == "qwen" else 31,
            }.get(name, 100)
            yield f"{lens}.centroid.{name}", a, budget + 1


def learnedcue(f, config, groups):
    for name in config["filters"]:
        p = name + "__"
        n = int(f[p + "count"])
        ix = f[p + "selection"]
        assert n == 7 + 8 * min(24, len(f["tokens"]) - 1)
        assert np.array_equal(ix[:7], np.arange(7)) and ix.min() >= 0 and ix.max() < n
        assert len(set(ix)) == min(n, 100)
        for rule in ["plain", "word", "context", "context_word"]:
            a = f[p + rule]
            if "word" in rule:
                seen = groups[a]
                assert len(np.unique(seen)) == 930 + len(np.unique(seen[:7]))
            yield f"learned.learnedcue.{name}.{rule}", a, n + int("context" in rule)


def tangent(f, config):
    for lens, spec in config.items():
        for name in spec["settings"]:
            k = f"{lens}__{name}__"
            a = f[k + "raw"]
            sel = f[k + "selection"]
            mag = f[k + "magnitude"]
            assert mag.shape == (93,) and np.isfinite(mag).all()
            assert (
                a.shape == (193, 10)
                and len(set(sel)) == 100
                and sel.min() >= 0
                and sel.max() < 193
            )
            assert np.array_equal(sel[:7], np.arange(7))
            yield f"{lens}.tangent.{name}", a[sel], 193
        yield f"{lens}.tangent.first", a[:100], 100


def ranker(f, config, groups):
    for l, params in config.items():
        for name, rule in params["settings"].items():
            a = f[l + "__" + name]
            assert a.shape == (100, 10)
            if not name.endswith("plain"):
                seen = groups[a]
                assert len(np.unique(seen)) == 930 + len(np.unique(seen[:7]))
            cost = 100 if rule["family"] == "state" else 100 + 2 * len(f["tokens"])
            yield f"{l}.ranker.{name}", a, cost


def pursuit(f, config):
    for l, params in config.items():
        for name in ("chosen", "seven", "native"):
            p = l + "__" + name + "__"
            a = f[p + "ids"][0]
            x = f[p + "raw"]
            assert a.shape == x.shape == (100, 10) and np.array_equal(x[:7], a[:7])
            assert np.isfinite(f[p + "ratio"]).all() and f[p + "threshold"].min() >= 9
            assert f[p + "trace"].shape[0] == (7 if name == "seven" else 100)
            # Charge even the repeated matrix rows of the seven-state control.
            yield f"{l}.pursuit.{name}", a, 193
            yield f"{l}.pursuit.{name}_seed", x, 100


def simple(f, config, groups):
    for l, setting in config.items():
        tr = f[l + "__trace"]
        assert tr.shape == (93, 4) and (tr[:, 2] > tr[:, 1]).all()
        assert tr[:, 0].min() >= 0 and tr[:, 0].max() == len(f["tokens"]) - 2
        assert len(set(tr[:, 0])) == max(1, len(f["tokens"]) - 2)
        assert 45 <= sum(tr[:, 3]) <= 48
        for source in ["current", "single", "layer", "time", "joint"]:
            for rule in ["raw", "word", "cue_raw", "context"]:
                a = f[l + "__" + source + "__" + rule]
                assert a.shape == (100, 10)
                if rule in ("word", "context"):
                    seen = groups[a]
                    assert len(np.unique(seen)) == 930 + len(np.unique(seen[:7]))
                cost = 100
                if rule in ("cue_raw", "context"):
                    cost += 1 if setting["context"]["mode"] == "mean" else 93
                yield f"{l}.simple.{source}.{rule}", a, cost


def blend(f, config, groups):
    for l, setting in config.items():
        q = 1 if setting["context"]["mode"] == "mean" else 93
        for source in ["joint", "single", "time", "seven", "cue"]:
            for rule in (
                ["full"] if source == "cue" else [*setting["policies"], "full_plain"]
            ):
                key = (
                    l + "__cue" if source == "cue" else l + "__" + source + "__" + rule
                )
                a = f[key]
                assert a.shape == (100, 10)
                if rule != "full_plain":
                    seen = groups[a]
                    assert len(np.unique(seen)) == 930 + len(np.unique(seen[:7]))
                # The worker batches the repeated seven with the same matrix
                # layout as the other controls. Charge all 100 projections.
                yield f"{l}.blend.{source}.{rule}", a, 100 + q


def innovation(f, config):
    for l, policies in config.items():
        for name in policies:
            p = l + "__" + name + "__"
            raw = f[p + "raw"]
            ix = f[p + "chosen"]
            tr = f[p + "trace"]
            assert raw.shape == (200, 10) and tr.shape == (200, 6)
            assert len(set(ix)) == 100 and ix.min() >= 0 and ix.max() < 200
            assert np.array_equal(ix[:7], np.arange(7)) and not tr[:7, -1].any()
            assert (tr[:, 1] < len(f["tokens"])).all() and (tr[:, 1] >= 0).all()
            yield f"{l}.innovation.{name}", raw[ix], 200


def fusion(f, config, groups):
    for l, setting in config.items():
        for source in ["joint", "single", "time", "seven", "current"]:
            for rule in setting["policies"]:
                a = f[l + "__" + source + "__" + rule]
                assert a.shape == (100, 10)
                seen = groups[a]
                assert len(np.unique(seen)) == 930 + len(np.unique(seen[:7]))
                yield f"{l}.fusion.{source}.{rule}", a, 100 + 2 * len(f["tokens"])


def mass(f, config, groups):
    for l, setting in config.items():
        q = 1 if setting["context"]["mode"] == "mean" else 93
        for source in ["joint", "single", "time", "seven"]:
            for branch, rules in setting["grid"].items():
                for rule in rules:
                    a = f["__".join([l, source, branch, rule])]
                    assert a.shape == (100, 10)
                    seen = groups[a]
                    assert len(np.unique(seen)) == 930 + len(np.unique(seen[:7]))
                    yield f"{l}.mass.{source}.{branch}.{rule}", a, 100 + q


def pack(m, phase):
    held, config, sig = verified(m, phase)
    if phase in ("surface", "centroid"):
        with np.load(OUT / m / phase / "groups.npz") as f:
            groups = f["groups"]
    if phase in ("learnedcue", "ranker", "simple", "blend", "fusion", "mass"):
        with np.load(OUT / m / "centroid/groups.npz") as f:
            groups = f["groups"]
    if phase == "final":
        assert (OUT / m / phase / "verified.json").is_file()
    mask = set(load(BENCH / "vocabulary-mask.json")[m])
    destination = OUT / m / (phase + "-predictions.npz")
    blocked = np.zeros(300000, dtype=bool)
    blocked[list(mask)] = True
    arrays = []
    sizes = []
    costs = []
    keys = None
    for i, r in enumerate(held):
        assert r["index"] == i
        with np.load(OUT / m / phase / "test" / f"{i:03d}.npz") as f:
            assert str(f["signature"]) == sig
            assert (
                int(f["index"]) == i
                and str(f["item"]) == r["item"]
                and str(f["task"]) == r["task"]
            )
            assert f["tokens"].tolist() == r["ids"]
            entries = list(
                dict(
                    core=core,
                    tree=tree,
                    final=final,
                    lexical=lexical,
                    adaptive=adaptive,
                    contrast=contrast,
                    tangent=tangent,
                    pursuit=pursuit,
                    mass=lambda f, c: mass(f, c, groups),
                    fusion=lambda f, c: fusion(f, c, groups),
                    innovation=innovation,
                    blend=lambda f, c: blend(f, c, groups),
                    simple=lambda f, c: simple(f, c, groups),
                    ranker=lambda f, c: ranker(f, c, groups),
                    learnedcue=lambda f, c: learnedcue(f, c, groups),
                    centroid=lambda f, c: centroid(f, c, groups, m),
                    surface=lambda f, c: surface(f, c, groups),
                    hybrid=lambda f, c: lexical(f, c, "hybrid"),
                )[phase](f, config)
            )
            names = [e[0] for e in entries]
            if keys is None:
                keys = names
            assert names == keys and len(names) == len(set(names))
            matrix = np.full((len(names), 100, 10), -1, dtype=np.int32)
            size = []
            cost = []
            for j, (name, a, c) in enumerate(entries):
                assert (
                    a.ndim == 2
                    and a.shape[1] == 10
                    and 7 <= len(a) <= 100
                    and 7 <= c <= 200
                )
                assert a.min() >= 0 and a.max() < len(blocked)
                assert (
                    not blocked[a].any()
                    and (np.diff(np.sort(a, axis=1), axis=1) > 0).all()
                )
                matrix[j, : len(a)] = a
                size.append(len(a))
                cost.append(c)
            arrays.append(matrix)
            sizes.append(size)
            costs.append(cost)
    pred = np.stack(arrays)
    if phase == "core":
        reference = {l: pred[:, keys.index(l + ".seven.plain"), :7] for l in LEN}
    else:
        with np.load(OUT / m / "core-predictions.npz") as orig:
            reference = {l: orig["baseline_" + l] for l in LEN}
    # Quantify any ranking changes from matmul shape. Never silently pool predictions.
    disagrees = {}
    set_changes = {}
    for j, name in enumerate(keys):
        lens = name.split(".")[0]
        if lens == "learned":
            lens = "logit"
        neq = np.any(pred[:, j, :7] != reference[lens], axis=(1, 2))
        if neq.any():
            disagrees[name] = np.flatnonzero(neq).tolist()
            altered = np.any(
                np.sort(pred[:, j, :7], axis=-1) != np.sort(reference[lens], axis=-1),
                axis=(1, 2),
            )
            if altered.any():
                set_changes[name] = np.flatnonzero(altered).tolist()
    if phase == "core":
        with open(BENCH / "target-ranks.csv") as g:
            ref = {
                (r["task"], r["item"], r["target"]): int(r["baseline"]) <= 10
                for r in csv.DictReader(g)
                if r["model"] == m
            }
        diff = []
        for i, r in enumerate(held):
            for word, forms in r["labels"].items():
                k = r["task"], r["item"], word
                if ref[k] != bool(np.isin(reference["jpp"][i], forms).any()):
                    diff.append(k)
        assert len(ref) == sum(len(r["labels"]) for r in held)
        assert not diff, diff
    audit = dict(
        model=m,
        phase=phase,
        methods=len(keys),
        prompts=len(held),
        signature=sig,
        max_readouts=int(np.max(costs)),
        max_lists=int(np.max(sizes)),
        first_seven_differences=disagrees,
        first_seven_set_changes=set_changes,
    )
    if phase == "fusion":
        with np.load(OUT / m / "ranker-predictions.npz") as q:
            old = q["pred"]
            old_names = q["names"].tolist()
            audit["ranker_replay_different_ids"] = {
                l: int(
                    np.sum(
                        pred[:, keys.index(l + ".fusion.joint.learned")]
                        != old[:, old_names.index(l + ".ranker.form_word")]
                    )
                )
                for l in LEN
            }
    if phase == "core":
        audit["baseline_target_disagreements"] = len(diff)
    (OUT / m / phase / "audit.json").write_text(json.dumps(audit, indent=2))
    print(
        m,
        phase,
        len(keys),
        "policies",
        len(held),
        "prompts",
        "first seven numerical differences",
        len(disagrees),
        flush=True,
    )
    tmp = destination.with_suffix(".tmp")
    with open(tmp, "wb") as g:
        np.savez_compressed(
            g,
            names=keys,
            pred=pred,
            length=np.asarray(sizes, dtype=np.int16),
            costs=np.asarray(costs, dtype=np.int16),
            signature=sig,
            **{"baseline_" + l: b for l, b in reference.items()},
        )
    tmp.replace(destination)


if __name__ == "__main__":
    for m in sys.argv[1:] or ("olmo", "qwen"):
        for phase in PHASES:
            if (OUT / m / phase / "complete.json").exists() and not (
                OUT / m / (phase + "-predictions.npz")
            ).exists():
                pack(m, phase)
