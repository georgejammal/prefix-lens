"""Apply the exact same dictionary rule to one-word WordNet animal entries."""

from analysis import read, OUT, S, save_csv, pct, boot
from country_gate import retell
from collections import defaultdict


def run():
    species = set(read(S / "animals.json"))
    test = read(S / "novel.json") + read(S / "reserve.json")
    assert {w for r in test for w in r["roles"][::2]} <= species
    results = []
    cases = []
    for backend, suffix in [("native", ""), ("volta", "-volta")]:
        for m in ("olmo", "qwen", "gemma"):
            folder = OUT / ("implicit-v1" + suffix) / m / "lexical"
            if not (folder / "metrics.json").exists():
                continue
            for method in ("J++", "Prefix", "final"):
                raw = read(folder / (method + "-context-0.json"))["predictions"]
                for flag in [False, True]:
                    groups = defaultdict(list)
                    for pred, r in zip(raw, test, strict=True):
                        assert pred["id"] == r["id"]
                        guess = retell(pred, flag, species)
                        record = dict(
                            backend=backend,
                            model=m,
                            method=method,
                            split=r["split"],
                            distinct=flag,
                            item=r["id"],
                            group=r["group"],
                            pair=r["pair"],
                            target=r["target"],
                            decoded="The {} will {} the {}.".format(
                                *[w or "[missing]" for w in guess]
                            ),
                            hit=int(guess == r["roles"]),
                            complete=int(None not in guess),
                        )
                        groups[r["split"]].append(record)
                        cases.append(record)
                    for s, rows in groups.items():
                        a = [r["hit"] for r in rows]
                        lo, hi = boot(a, [r["group"] for r in rows])
                        results.append(
                            dict(
                                backend=backend,
                                model=m,
                                method=method,
                                split=s,
                                distinct=flag,
                                n=len(rows),
                                complete=sum(r["complete"] for r in rows),
                                correct=sum(a),
                                exact=pct(a),
                                low=lo,
                                high=hi,
                                both=sum(
                                    x * y for x, y in zip(a[::2], a[1::2], strict=True)
                                ),
                            )
                        )
    save_csv("animals", results)
    save_csv("animal_sentences", cases)
    print("Animal filters", len(results))


if __name__ == "__main__":
    run()
