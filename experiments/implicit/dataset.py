"""Build a small self-contained research dataset. Reject overlapping sentence labels."""

import hashlib, json, re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "srcdata"
OUT = HERE.parents[1] / "outputs/implicit-report"
OUT.mkdir(exist_ok=True, parents=True)
sizes = dict(
    extra=791,
    hops=433,
    distractors=432,
    sentences=1152,
    transfer=720,
    novel=264,
    reserve=264,
    roleswap=144,
    delegations=1056,
    held=376,
    voice=792,
    countries=252,
    animals=5934,
)


def absent(text, word):
    return not re.search(r"\b" + re.escape(word.lower()) + r"\b", text.lower())


def main():
    rows = {k: json.loads((SOURCE / (k + ".json")).read_text()) for k in sizes}
    assert {k: len(v) for k, v in rows.items()} == sizes
    h = {r["name"]: r for r in rows["hops"]}
    assert len(h) == 433 and sum("peer" in r for r in h.values()) == 432
    for k, x in h.items():
        if "peer" not in x:
            continue
        p = h[x["peer"]]
        assert (
            p["peer"] == k
            and x["intermediate"] == p["swap_to"]
            and x["answer"] == p["swap_answer"]
        )
        assert all(
            absent(x["prompt"], s)
            for s in (x["intermediate"], p["intermediate"], p["answer"])
        )
    extra = rows["extra"]
    assert len(set(x["prompt"] for x in extra)) == 791
    for v in extra:
        assert all(absent(v["prompt"], t) for t in v["targets"])
    groups = {}
    for k in [
        "sentences",
        "transfer",
        "novel",
        "reserve",
        "delegations",
        "held",
        "voice",
    ]:
        v = rows[k]
        assert len({r["prompt"] for r in v}) == len(v)
        for a, b in zip(v[::2], v[1::2], strict=True):
            assert a["pair"] == b["pair"] and a["roles"] == b["roles"][::-1]
            assert Counter(re.findall(r"\w+", a["prompt"].lower())) == Counter(
                re.findall(r"\w+", b["prompt"].lower())
            )
            assert all(
                absent(a["prompt"], t) and absent(b["prompt"], t) for t in a["roles"]
            )
        groups[k] = set(w for r in v for w in r["roles"][::2])
    assert (
        sum(len(groups[k]) for k in ["sentences", "novel", "reserve"])
        == len(groups["sentences"] | groups["novel"] | groups["reserve"])
        == 36
    )
    known = {
        w for r in rows["delegations"] if r["split"] == "train" for w in r["roles"][::2]
    }
    fresh = {
        w
        for r in rows["delegations"]
        if r["split"] in ["countries", "syntax"]
        for w in r["roles"][::2]
    }
    assert len(known) == len(fresh) == 12 and not known & fresh
    assert not {r["group"] for r in rows["sentences"] if r["split"] == "train"} & {
        r["group"]
        for r in rows["sentences"] + rows["transfer"]
        if r["split"] != "train"
    }
    original = rows["delegations"]
    city = lambda rows: {r[k] for r in rows for k in ["city_a", "city_b"]}
    assert not city(original) & city(rows["held"])
    withheld = {
        w
        for r in rows["held"]
        if r["split"] == "held_countries"
        for w in r["roles"][::2]
    }
    assert len(withheld) == 8 and not (known | fresh) & withheld
    assert set(rows["countries"].values()) >= withheld | fresh | known
    assert len(groups["voice"]) == 12 and not groups["voice"] & (
        known | fresh | withheld
    )
    assert not city(rows["voice"]) & city(original + rows["held"])
    for i in range(0, 792, 6):
        six = rows["voice"][i : i + 6]
        assert [v["split"] for v in six] == [
            "active",
            "active",
            "passive",
            "passive",
            "paraphrase",
            "paraphrase",
        ]
        assert len({v["prompt"].rsplit(". ", 1)[0] for v in six}) == 1
        assert all(v["roles"] == six[j % 2]["roles"] for j, v in enumerate(six))
    for v in rows["roleswap"]:
        assert all(
            absent(v[key] + v["tail"] + q, v[label])
            for key in ("left", "right")
            for label in ("original", "replacement", "shared")
            for q in v["questions"]
        )
    manifest = {}
    with ZipFile(OUT / "expanded-prompts.zip", "w", ZIP_DEFLATED) as out:
        out.write(HERE / "DATA.md", "README.md")
        out.write(SOURCE / "WordNet-LICENSE.txt", "WordNet-LICENSE.txt")
        for key, n in sizes.items():
            p = SOURCE / (key + ".json")
            manifest[p.name] = dict(
                records=n, sha256=hashlib.sha256(p.read_bytes()).hexdigest()
            )
            out.write(p, p.name)
        out.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
    print("Dataset checks passed", sizes)


if __name__ == "__main__":
    main()
