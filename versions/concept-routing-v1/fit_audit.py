"""Descriptive fit-only measurements. No evaluation targets or scoring."""

from report import np, DEST, OUT, json, Counter, write, sys
from select_heads import Selector


def inspect(model):
    folder = DEST if model == "olmo" else DEST / "qwen"
    meta = json.loads(
        (
            (OUT / "context-components-v1/olmo/manifest.json")
            if model == "olmo"
            else folder / "manifest.json"
        ).read_text()
    )
    cases = meta["dev"]
    freq = Counter(c["task"] for c in cases)
    weight = []
    raw = []
    checks = []
    for i, c in enumerate(cases):
        with np.load(folder / "fit" / f"{i:03d}.npz") as z:
            assert list(c["labels"]) == list(z["targets"]) and c["item"] == str(
                z["item"]
            )
            assert not any(set(ids) & set(c["ids"]) for ids in c["labels"].values())
            raw.append(
                {
                    k: z[k]
                    for k in (
                        "mapped_pair",
                        "native_pair",
                        "mapped_mix",
                        "native_mix",
                        "mapped_state",
                    )
                }
            )
            checks.append(z["min_cos"])
            weight.extend(
                [1 / (5 * freq[c["task"]] * len(c["labels"]))] * len(c["labels"])
            )
    data = {k: np.concatenate([a[k] for a in raw], axis=-1) for k in raw[0]}
    blocks = meta.get("blocks", list(range(31)))
    data.update(
        weights=np.array(weight),
        route=np.zeros((len(weight), len(blocks)), int),
        blocks=blocks,
    )
    for k in ("mapped_pair", "native_pair"):
        data[k] = data[k].min(2)
    sel = Selector(data)
    if (folder / "plan.json").exists():
        cfg = json.loads((folder / "plan.json").read_text())
        for k, order in sel.fixed.items():
            assert [[blocks[h // sel.H], int(h % sel.H)] for h in order] == cfg[
                "fixed_heads"
            ][k]
    rows = []

    def add(tag, r):
        assert r.shape == (len(weight),)
        rows.append(
            dict(
                model=model,
                fit_only=tag,
                hits=int((r <= 10).sum()),
                targets=len(weight),
                fit_recall10=100 * np.dot(weight, (r <= 10)),
            )
        )

    add("J++-all", data["mapped_state"].min(0))
    add("J++-31", sel.base)
    for k, order in sel.fixed.items():
        rank = sel.r["mapped_mix" if k == "fixed_mix" else "mapped_pair"]
        for n in (16, 32, 64):
            if n > len(order):
                continue
            pred = rank[order[:n]].min(0)
            if k == "fixed_plus":
                pred = np.minimum(pred, sel.base)
            add(f"{k}-{n}heads", pred)
    for k, v in sel.r.items():
        add("bank-" + k, v.min(0))
    print(model, "fit", np.min(checks, axis=0))
    for row in rows:
        print(row["fit_only"], row["hits"], round(row["fit_recall10"], 2))
    write(folder / "development-only.csv", rows)


if __name__ == "__main__":
    for m in sys.argv[1:] or ("olmo", "qwen"):
        inspect(m)
