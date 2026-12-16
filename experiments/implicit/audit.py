"""Check archived and newly measured matched budgets and quantify numerical sensitivity."""

from analysis import get, save_csv, OUT, HERE, READERS, pct
import csv


def compare(m, part, base, other, ref, trial):
    records = []
    for k in sorted(set(base) & set(other)):
        for method in READERS:
            x = base[k][method]
            y = other[k][method]
            records.append(
                dict(
                    model=m,
                    task=part,
                    example=k,
                    method=method,
                    reference=ref,
                    trial=trial,
                    x=x,
                    y=y,
                )
            )
    for method in READERS:
        rows = [v for v in records if v["method"] == method]
        if rows:
            print(
                m,
                part,
                ref,
                trial,
                method,
                len(rows),
                "rank_agreement",
                pct([v["x"] == v["y"] for v in rows]),
                "hit_agreement",
                pct([(v["x"] <= 10) == (v["y"] <= 10) for v in rows]),
            )
    return records


def audit():
    table = []
    coverage = []
    for m, n in [("olmo", 31), ("qwen", 63), ("gemma", 59)]:
        for part in ["test", "official", "extra"]:
            runs = {}
            if m != "gemma" and part == "test":
                path = (
                    HERE.parents[1]
                    / "prefix-lens/results/format-audit-v1/reference"
                    / m
                    / "target_ranks.csv"
                )
                if path.exists():
                    with path.open() as fp:
                        runs["archive"] = {
                            (r["task"], r["item"], r["target"]): {
                                "J++": int(r["jpp_rank"]),
                                "Prefix": int(r["prefix_lens_rank"]),
                            }
                            for r in csv.DictReader(fp)
                        }
            for backend, suffix in [("native", ""), ("volta", "-volta")]:
                root = OUT / ("implicit-v1" + suffix) / m
                if not (root / (part + ".json")).exists():
                    continue
                rows = get(root / part)
                current = {}
                for r in rows:
                    if not r.get("methods"):
                        continue
                    c = r["case"]
                    assert r["cosine"] > 0.98
                    for u, label in enumerate(
                        r["keep"] if part == "extra" else r["labels"]
                    ):
                        key = (c["task"], c.get("name", c.get("item")), label)
                        assert key not in current
                        assert all(len(r["methods"][x][u]) == n for x in READERS)
                        current[key] = {x: min(r["methods"][x][u]) for x in READERS}
                for k in runs:
                    overlap = set(runs[k]) & set(current)
                    coverage.append(
                        dict(
                            model=m,
                            split=part,
                            reference=k,
                            trial=backend,
                            common=len(overlap),
                            only_reference=len(runs[k]) - len(overlap),
                            only_trial=len(current) - len(overlap),
                        )
                    )
                    if m != "gemma" or part != "test":
                        assert set(runs[k]) == set(current), (
                            k,
                            backend,
                            list((set(runs[k]) ^ set(current)))[:3],
                        )
                    table += compare(m, part, runs[k], current, k, backend)
                runs[backend] = current
    save_csv("numerics", table)
    save_csv("hardware_coverage", coverage)


if __name__ == "__main__":
    audit()
