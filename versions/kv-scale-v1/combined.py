"""One table of serial experiments and their per-prompt differences."""

from summarize import load, export, eligible, get, diff, OUT
from methods import CLEAN, VANILLA
from statistics import mean, median
import json


def serial():
    first, configs = load("confirm")
    second, extra = load("extra")
    assert set(first) == set(second) and len(first) == 85
    for n, d in first.items():
        other = second[n]
        assert (
            d["ref"] == other["ref"]
            and d["rows"][VANILLA.name] == other["rows"][VANILLA.name]
        )
        assert d["winner"] == other["winner"]
        d["rows"].update(other["rows"])
    rows = list(dict.fromkeys(configs + extra))
    one, five = eligible(first)
    results = []
    contrasts = []
    for p in sorted(
        rows,
        key=lambda x: (
            ["seven", "ij", "i", "final", "none"].index(x.base),
            x.mode != "off",
            ["selected", "other_key", "toward", "random_plane"].index(x.direction),
        ),
    ):
        record = diff(first, one, p, p.baseline())
        rec5 = diff(first, five, p, p.baseline(), 5)
        failed = sum(
            get(first[n], p)["swap_rank"] != 1
            and get(first[n], p)["original_rank"] != 1
            for n in one
        )
        q = [x for n in one for x in (get(first[n], p).get("query") or []) if x[-1]]
        scores = dict(
            base=p.base,
            strength=p.strength,
            mode=p.mode,
            direction=p.direction,
            top1=record["hits"],
            eligible1=len(one),
            pct1=round(100 * record["hits"] / len(one), 2),
            gains_vs_base=record["gains"],
            losses_vs_base=record["losses"],
            top5=rec5["hits"],
            eligible5=len(five),
            pct5=round(100 * rec5["hits"] / len(five), 2),
            neither_top1=failed,
            median_change_pct=round(100 * median(x[1] / x[2] for x in q), 3)
            if q
            else "",
            fraction_capped=mean(x[3] for x in q) if q else "",
            name=p.name,
        )
        results.append(scores)
        print(
            p.base,
            p.mode,
            p.direction,
            record["hits"],
            rec5["hits"],
            record["gains"],
            record["losses"],
            failed,
        )
        refs = [VANILLA, p.baseline()]
        if p.mode != "off":
            refs.extend(
                [
                    p._replace(direction=t)
                    for t in ("selected", "random_plane", "toward", "other_key")
                ]
            )
        for r in dict.fromkeys(refs):
            if r != p and (r in rows or r == CLEAN):
                contrasts.append(diff(first, one, p, r))
                contrasts.append(diff(first, five, p, r, 5))
    export("serial-results", results)
    export("serial-pairs", contrasts)
    print(
        "winner(s)", json.loads((OUT / "qwen/selection.json").read_bytes())["winners"]
    )


if __name__ == "__main__":
    serial()
