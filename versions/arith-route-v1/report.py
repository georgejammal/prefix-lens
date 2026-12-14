"""Aggregate all locked methods, including the two-direction counterfactual check."""

from pathlib import Path
import numpy as np, csv, json, hashlib

root = Path(__file__).resolve().parent
out = root.parents[1] / "outputs" / root.name
ar = out / "raw"
if (root.parent / "results" / root.name).is_dir():
    out = ar = root.parent / "results" / root.name


def dump(name, rows):
    with (out / (name + ".csv")).open("w") as fh:
        dest = csv.DictWriter(fh, fieldnames=list(rows[0]))
        dest.writeheader()
        dest.writerows(rows)


def load(split):
    return json.loads((root / (split + ".json")).read_text())


def signature(*paths):
    return hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()


sig = signature(
    root / "main.py",
    root / "fit.json",
    root / "contrast.json",
    root / "official.json",
    root.parent / "concept-routing-v1/representation.py",
    root.parent / "live-kv-v1/reader.py",
)


def methods(d):
    basic = [
        "logit",
        "jpp",
        "prefix",
        "fit_att",
        "fit_mix",
        "group",
        "random_mix",
        "pool_state",
        "pool_att",
        "pool_native",
        "pool_net",
        "pool_both",
    ]
    vals = {k: d[k] for k in basic}
    anchors = np.arange(4, 29, 4)
    vals.update(
        jpp7=vals["jpp"][anchors],
        prefix31=vals["prefix"][:31],
        fit_mix31=vals["fit_mix"][:31],
    )
    # All portfolio decisions are fixed without consulting any individual test label.
    for k in ["group", "fit_mix", "prefix", "pool_att", "pool_net", "pool_both"]:
        vals["jpp+" + k] = np.vstack((vals["jpp"], vals[k][:33]))
    for k, x in vals.items():
        assert (
            x.ndim == 2
            and x.shape[1] == 16
            and 0 < len(x) <= 64
            and (x[:, :6] > 0).all()
        )
    return vals


def score(split):
    allrows = []
    cases = load(split)
    ranks = {}
    for i, c in enumerate(cases):
        with np.load(ar / f"{split}-{i:03}.npz") as r:
            assert (
                str(r["sig"]) == sig
                and str(r["item"]) == c["name"]
                and min(r["ck"]) > 0.98
            )
            assert all(r["coords"][:, 2] >= 1) and max(r["coords"][:, 2]) < len(
                r["ids"]
            )
            if split == "contrast":
                assert not r["visible"][:2].any()
                if i % 2:
                    assert (
                        c["foil"] == cases[i - 1]["intermediates"][0]
                        and c["intermediates"][0] == cases[i - 1]["foil"]
                    )
            ranks[i] = methods(r)
            for name, x in ranks[i].items():
                y, f, op, op_f, raw, raw_f = map(int, x[:, :6].min(0))
                allrows.append(
                    dict(
                        split=split,
                        index=i,
                        item=c["name"],
                        prompt=c["prompt"],
                        number=c["intermediates"][0],
                        foil=c["foil"],
                        operator=c["intermediates"][1],
                        answer=c["target"],
                        predicted=str(r["pred"]),
                        correct=bool(r["correct"]),
                        exact=str(r["pred"]).strip() == c["target"].strip(),
                        visible=bool(r["visible"][0]),
                        foil_visible=bool(r["visible"][1]),
                        method=name,
                        lists=len(x),
                        number_rank=y,
                        foil_rank=f,
                        op_rank=op,
                        op_foil_rank=op_f,
                        numeral_rank=raw,
                        numeral_foil_rank=raw_f,
                        winning_index=int(x[:, 0].argmin()),
                        foil_in_same_list=int(x[x[:, 0].argmin(), 1]),
                    )
                )
    return allrows


def summarize(rows):
    sm = []
    for split in ["official", "contrast"]:
        for method in dict.fromkeys(x["method"] for x in rows):
            base = [x for x in rows if x["method"] == method and x["split"] == split]
            for subset, keep in [
                ("all", lambda r: True),
                ("correct", lambda r: r["correct"]),
                ("exact", lambda r: r["exact"]),
                ("neither_visible", lambda r: not (r["visible"] or r["foil_visible"])),
            ]:
                chosen = [r for r in base if keep(r)]
                if not chosen:
                    continue
                for role, ky, kf in [
                    ("number", "number_rank", "foil_rank"),
                    ("numeral", "numeral_rank", "numeral_foil_rank"),
                    ("operation", "op_rank", "op_foil_rank"),
                ]:
                    y, f = np.array([(r[ky], r[kf]) for r in chosen]).T
                    wins = y < f
                    pair = split == "contrast" and subset == "all"
                    sm.append(
                        dict(
                            split=split,
                            subset=subset,
                            method=method,
                            lists=chosen[0]["lists"],
                            role=role,
                            n=len(y),
                            hit1=sum(y == 1),
                            hit10=sum(y <= 10),
                            foil10=sum(f <= 10),
                            hit_only=sum((y <= 10) & (f > 10)),
                            foil_only=sum((y > 10) & (f <= 10)),
                            win=sum(wins),
                            tie=sum(y == f),
                            loss=sum(y > f),
                            both_directions=sum(wins[::2] & wins[1::2]) if pair else "",
                            pairs=len(y) // 2 if pair else "",
                            recall10_pct=round(100 * np.mean(y <= 10), 2),
                            foil10_pct=round(100 * np.mean(f <= 10), 2),
                            margin_pp=round(
                                100 * (np.mean(y <= 10) - np.mean(f <= 10)), 2
                            ),
                        )
                    )
    return sm


def audit():
    with np.load(ar / "weights.npz") as w:
        assert str(w["sig"]) == sig
        ranks = []
        for key in ["att", "native", "net", "state", "both"]:
            assert np.isclose(np.linalg.norm(w[key]), 1)
            for i in np.argsort(-abs(w[key])):
                state = key == "state" or (key == "both" and i < 31)
                j = i - 31 if not state and key == "both" else i
                ranks.append(
                    dict(
                        algorithm=key,
                        layer=j if state else j // 32,
                        head="" if state else j % 32,
                        weight=w[key][i],
                    )
                )
        dump("weights", ranks)
    assert len(list(ar.glob("fit-*.npz"))) == 96
    for i in range(96):
        with np.load(ar / f"fit-{i:03}.npz") as d:
            assert str(d["sig"]) == sig and d["att"].shape == (992,)


if __name__ == "__main__":
    audit()
    rows = score("official") + score("contrast")
    dump("per-prompt", rows)
    checks = []
    for method in dict.fromkeys(r["method"] for r in rows):
        items = [r for r in rows if r["split"] == "contrast" and r["method"] == method]
        for l, r in zip(items[::2], items[1::2], strict=True):
            assert l["number"] == r["foil"] and r["number"] == l["foil"]
            a, b = l["numeral_rank"], l["numeral_foil_rank"]
            c, d = r["numeral_rank"], r["numeral_foil_rank"]
            checks.append(
                dict(
                    method=method,
                    left=l["prompt"],
                    right=r["prompt"],
                    left_goal=l["number"],
                    right_goal=r["number"],
                    left_rank=a,
                    left_foil=b,
                    right_rank=c,
                    right_foil=d,
                    switch=a < b and c < d,
                    top10_switch=max(a, c) <= 10 and a < b and c < d,
                    both_answers_exact=l["exact"] and r["exact"],
                )
            )
    dump("paired-switches", checks)
    sm = summarize(rows)
    dump("summary", sm)
    for s in sm:
        if s["role"] == "number" and s["subset"] == "all":
            print(
                s["split"],
                s["method"],
                *[
                    s[k]
                    for k in [
                        "n",
                        "hit10",
                        "foil10",
                        "win",
                        "tie",
                        "loss",
                        "both_directions",
                    ]
                ],
            )
