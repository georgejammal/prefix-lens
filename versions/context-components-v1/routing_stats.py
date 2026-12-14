"""Aggregate native swaps and counterfactual head tests on OLMo. No fitting."""

from review import OUT, save
from pathlib import Path
import numpy as np, json, csv

root = OUT / "olmo" / "routing"


def read(p):
    return json.loads(p.read_text())


def records():
    meta = read(root / "prompts.json")
    cases = meta["prompts"]
    full = []
    for name, c in cases.items():
        path = root / (name + ".json")
        if not path.is_file():
            continue
        item = read(path)
        assert item["signature"] == meta["signature"] and item["cosine"] > 0.999
        for key, w in item["scores"].items():
            full.append(
                dict(
                    name=name,
                    cue=c["cue"],
                    released=c["released"],
                    prompt=c["prompt"],
                    source=c["concept"],
                    target=c["swap"],
                    answer=c["answer"],
                    alternative=c["alt"],
                    intervention=key,
                    **w,
                )
            )
        print(
            name,
            c["tokens"][c["start"] : c["stop"]],
            [
                (k, v["word"], v["old"], v["new"])
                for k, v in item["scores"].items()
                if k in ("clean", "seven_dense", "all_dense", "all_cue", "all_past")
            ],
        )
    if full:
        save("olmo-swap-results.csv", full)
    return cases


def readout(cases):
    p = root / "readout.json"
    if not p.is_file():
        return
    data = read(p)
    detail = []
    for name, d in data.items():
        for method, ar in d.items():
            for layer in range(31):
                for j, site in enumerate(["cue_end", "final"]):
                    detail.append(
                        dict(
                            name=name,
                            method=method,
                            layer=layer,
                            site=site,
                            **{key: mat[layer][j] for key, mat in ar.items()},
                        )
                    )
    save("olmo-bridge-ranks.csv", detail)


def tabulate():
    cases = records()
    readout(cases)
    items = sorted((root / "traces").glob("*.json"))
    if not items:
        return
    effects = []
    heads = []
    profiles = []
    layers = []
    pairs = []
    srcs = {n: read(root / (n + ".json"))["scores"] for n in cases}
    for path in items:
        s = read(path)
        c = cases[s["name"]]
        rows = s["rows"]
        check = s["check"]
        base = check["source"]["gap"]
        dest = check["donor"]["gap"]
        factors = dict(name=c["name"], condition=s["condition"], donor=s["donor"])
        assert srcs[c["name"]]["clean"] == check["source"]
        if s["condition"] == "natural":
            assert check["donor"]["new"] == srcs[c["peer"]]["clean"]["old"]
        else:
            assert check["donor"] == srcs[c["name"]][s["condition"]]
        for key, w in rows.items():
            native = check.get(key, {})
            effects.append(
                dict(
                    **factors,
                    patch=key,
                    original=c["answer"],
                    replacement=c["alt"],
                    clean_gap=base,
                    target_gap=dest,
                    gap_change=w["gap"] - rows["clean"]["gap"],
                    **w,
                    checked_gap=native.get("gap"),
                    checked_word=native.get("word"),
                    checked_old=native.get("old"),
                    checked_new=native.get("new"),
                )
            )
        with np.load(path.with_suffix(".npz")) as z:
            data = {k: z[k] for k in z}
        p = data.pop("attention")
        q = data.pop("donor_attention")
        assert p.shape == q.shape == (32, 32, len(c["tokens"]), len(c["tokens"]))
        assert np.allclose(p.sum(-1), 1, atol=1e-5) and (np.triu(p, 1) == 0).all()
        assert np.allclose(
            data["pattern_dot"] + data["value_dot"],
            data["delta"] ** 2,
            atol=0.003,
            rtol=1e-4,
        )
        nz = data["effect"].ravel()
        order = np.argsort(-nz, kind="stable")
        j, h = np.unravel_index(order[0], (32, 32))
        top8 = order[:8]
        denom = data["delta"].astype(float).__pow__(2).sum()
        if denom < 1e-12:
            denom = np.nan

        def fraction(z):
            return z.sum() / denom

        features = {
            k: np.mean(data[k])
            for k in ["cue", "suffix", "self", "first", "entropy", "tv", "tv_q", "tv_k"]
        }
        features.update(
            pattern_share=fraction(data["pattern_dot"]),
            value_share=fraction(data["value_dot"]),
            top_layer=j,
            top_head=h,
            best_move=float(nz.max()),
        )
        for k in ["cue", "tv", "delta", "cue_energy", "value_term", "pattern_term"]:
            order2 = np.argsort(-data[k].ravel(), kind="stable")
            features[k + "_overlap8"] = len(set(top8) & set(order2[:8]))
            features[k + "_percentile8"] = np.mean(
                (1023 - np.argsort(order2)[top8]) / 1023
            )
        for idx in range(32):
            act = rows["layer_" + str(idx)]
            omit = rows["omit_" + str(idx)]
            lock = rows["lock_mlp_" + str(idx)]
            layers.append(
                dict(
                    **factors,
                    layer=idx,
                    gap=act["gap"],
                    with_layer=act["gap"] - rows["clean"]["gap"],
                    without_layer=rows["all"]["gap"] - omit["gap"],
                    without_mlp=rows["all"]["gap"] - lock["gap"],
                    through=rows[f"through_{idx}"]["gap"],
                    onward=rows[f"from_{idx}"]["gap"],
                    **{k: v[idx].mean() for k, v in data.items()},
                )
            )
            for hd in range(32):
                heads.append(
                    dict(
                        **factors,
                        layer=idx,
                        head=hd,
                        **{k: float(v[idx, hd]) for k, v in data.items()},
                    )
                )
        for r in ["through", "from"]:
            hit = [i for i in range(32) if rows[r + "_" + str(i)]["new"] == 1]
            features[r + "_flip"] = (
                (min(hit) if r == "through" else max(hit)) if hit else None
            )
        # Replicate the clean run in the identical numerical path for each comparison.
        for key in [
            "clean",
            "all",
            "k",
            "v",
            "q",
            "qk",
            "qv",
            "qkv",
            "cue_kv",
            "suffix_kv",
            "before_kv",
            "fixed_query",
            "weights_only",
            "values_fixed_map",
            "lock_all_mlp",
            "effect_keep_1",
            "effect_keep_8",
            "effect_drop_8",
            "effect_keep_32",
            "effect_keep_64",
            "cue_keep_8",
            "tv_keep_8",
            "delta_keep_8",
            "cairo_keep_8",
            "cairo_keep_32",
            "cairo_drop_32",
        ]:
            w = check.get(key, rows.get(key))
            features[key + "_gap"] = w["gap"] if w else None
            features[key + "_hit"] = int(w["new"] == 1) if w else None
        features["random8_gap"] = np.mean(
            [rows[f"random8_{i}"]["gap"] for i in range(10)]
        )
        features["random8_hit"] = np.mean(
            [rows[f"random8_{i}"]["new"] == 1 for i in range(10)]
        )
        features["max_gap_error"] = max(
            abs(rows[k]["gap"] - check[k]["gap"]) for k in set(rows) & set(check)
        )
        features["check_flips_disagree"] = sum(
            (rows[k]["new"] == 1) != (check[k]["new"] == 1)
            for k in set(rows) & set(check)
        )
        features["min_cos"] = min(check["end_cos"])
        profiles.append(
            dict(
                **factors,
                clean_correct=int(check["source"]["old"] == 1),
                donor_correct=int(check["donor"]["new"] == 1),
                base=base,
                donor_gap=dest,
                **features,
            )
        )
    save("olmo-interventions.csv", effects)
    save("olmo-heads.csv", heads)
    save("olmo-layer-paths.csv", layers)
    save("olmo-routing.csv", profiles)
    print("Saved", len(profiles), len(effects), len(heads))
    for group in ["natural", "all_cue", "all_past"]:
        g = [
            r
            for r in profiles
            if r["condition"] == group and r["clean_correct"] and r["donor_correct"]
        ]
        if not g:
            continue
        print("Group", group, len(g))
        for k in [
            "base",
            "donor_gap",
            "tv",
            "tv_q",
            "tv_k",
            "pattern_share",
            "value_share",
            "cue_overlap8",
            "tv_overlap8",
            "delta_overlap8",
            "cue_percentile8",
            "tv_percentile8",
            "delta_percentile8",
            "min_cos",
            "max_gap_error",
            "check_flips_disagree",
            "through_flip",
        ]:
            a = [r[k] for r in g if r[k] != None]
            print(k, round(float(np.mean(a)), 4) if a else "-")
        for key in [k.split("_hit")[0] for k in g[0] if k.endswith("_hit")]:
            a = [r for r in g if r[key + "_hit"] != None]
            if not a:
                continue
            gain = np.array([r[key + "_gap"] - r["base"] for r in a])
            print(
                key,
                len(a),
                round(sum(r[key + "_hit"] for r in a), 2),
                round(gain.mean(), 3),
                round(100 * gain.sum() / sum(r["donor_gap"] - r["base"] for r in a), 2),
            )


if __name__ == "__main__":
    tabulate()
