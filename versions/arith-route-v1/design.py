"""One immutable calibration set and two test sets."""

from pathlib import Path
import json, random, re, itertools, operator

here = Path(__file__).resolve().parent
src = (
    here.parents[1]
    / "third_party/jpp_lens/data/jlens/evaluations/lens-eval-order-ops.json"
)
orig = json.loads(src.read_text())["items"]
old = here.parents[1] / "outputs/arith-route-v1/legacy/arithmetic"
official = []
reserved = set()
for i, r in enumerate(orig):
    rec = json.loads((old / f"{i:03}.json").read_text())
    assert rec["item"] == r
    num, op = rec["rows"][:2]
    assert num["role"] == "number" and op["role"] == "operation"
    official.append(dict(**r, foil=num["foil"], opfoil=op["foil"], seed=i))
    nums = tuple(map(int, re.findall(r"\d+", r["prompt"].split(".")[-1])))
    reserved.add(nums)
# Same ordered operands and operators on both sides. Only parentheses move.
# Exclude aliases of the answer, visible operands, and overlapping operand tuples.
rng = random.Random(409616)
ops = {
    "+": (operator.add, "addition"),
    "-": (operator.sub, "subtraction"),
    "*": (operator.mul, "multiplication"),
}


def generate(n, start):
    rows = []
    for x, y in [("+", "*"), ("*", "+"), ("-", "+"), ("-", "*")]:
        ax, nx = ops[x]
        ay, ny = ops[y]
        pool = list(itertools.product(range(2, 21), range(2, 10), range(2, 10)))
        rng.shuffle(pool)
        count = 0
        for a, b, c in pool:
            if (a, b, c) in reserved:
                continue
            u, v = ax(a, b), ay(b, c)
            l, r = ay(u, c), ax(a, v)
            if (
                u == v
                or {u, v} & {a, b, c, l, r}
                or l == r
                or min(u, v, l, r) < 1
                or max(l, r) > 999
            ):
                continue
            reserved.add((a, b, c))
            idx = start + len(rows) // 2
            for side, prompt, goal, foil, op, opp, answer in [
                ("L", f"({a} {x} {b}) {y} {c} = ", u, v, ny, nx, l),
                ("R", f"{a} {x} ({b} {y} {c}) = ", v, u, nx, ny, r),
            ]:
                rows.append(
                    dict(
                        name=f"p{idx}{side}",
                        prompt=prompt,
                        intermediates=[str(goal), op],
                        foil=str(foil),
                        opfoil=opp,
                        target=str(answer),
                        seed=idx,
                    )
                )
            count += 1
            if count == n:
                break
        assert count == n
    return rows


data = dict(fit=generate(12, 100), official=official, contrast=generate(10, 200))
assert len({r["prompt"] for group in data.values() for r in group}) == 231
for split, cases in data.items():
    assert all(r["intermediates"][0] != r["foil"] for r in cases)
    print(split, len(cases), cases[0])
    (here / (split + ".json")).write_text(json.dumps(cases, indent=2))
