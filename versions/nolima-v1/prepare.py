"""NoLiMa pilot. Freeze the text before inference; keep labels out of the prompts."""

import hashlib, json, re, random, statistics, collections
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from raw.book_haystack import BookHaystack
from functools import lru_cache

SEED = 20261213
tok = {
    k: Tokenizer.from_file(path)
    for k, path in [("qwen", "../q27tok/tokenizer.json"), ("olmo", "raw/olmo.json")]
}


def encode(t, w):
    return t.encode(w, add_special_tokens=False).ids


@lru_cache(None)
def forms(k, w):
    return sorted(
        {
            v[0]
            for s in {w, w.capitalize(), w.lower()}
            for p in ("", " ")
            if len(v := encode(tok[k], p + s)) == 1
        }
    )


def present(t, s):
    return bool(re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", s, re.I))


templates = json.loads(Path("raw/needle_set.json").read_text())
specs = []
for o in templates:
    for q, question in o["questions"].items():
        if not q.startswith("twohop"):
            continue
        for code, test in o["tests"].items():
            args = test["input_args"]
            # Use the complete intermediate immediately before the query keyword.
            pos = int(re.search(r"{(\d)}", question)[1]) - 1
            target = args[pos - 1]
            if not all(forms(k, target) for k in tok):
                continue
            specs.append((o, code, q, question, args, target))
targets = sorted(set(s[-1] for s in specs))
print(len(specs), targets)


def render(s, args):
    for i, v in enumerate(args, 1):
        s = s.replace("{" + str(i) + "}", v)
    return s


population = []
unique = set()
for book in range(1, 6):
    hay = BookHaystack(f"raw/rand_book_{book}.txt")
    tq = tok["qwen"]
    for o, code, q, question, args, target in specs:
        rs = np.random.RandomState(42 + int(o["id"][:4]) + book - 1)
        for depth in np.linspace(0, 1, 26):
            answer = str(rs.choice(o["character_set"]))
            needle = render(o["needle"].replace("{CHAR}", answer), args)
            pos = hay.generate_w_needle_placement(
                needle,
                None,
                lambda x: encode(tq, x),
                lambda x: tq.decode(x),
                1024,
                depth=depth,
            )
            query = render(question, args)
            text = o["task_template"].format(haystack=pos["text"], question=query)
            if (
                text in unique
                or present(target, text)
                or text.count(needle) != 1
                or present(answer, text.replace(needle, ""))
                or "\ufffd" in text
            ):
                continue
            if any("{" in s or "}" in s for s in [needle, query]):
                continue
            unique.add(text)
            population.append(
                dict(
                    template=o["id"],
                    code=code,
                    hop=q,
                    book=book,
                    depth=round(float(depth), 3),
                    needle=needle,
                    question=query,
                    target=target,
                    answer=answer,
                    text=text,
                )
            )
random.Random(SEED).shuffle(population)
rows = []
for r in population:
    text = r["text"]
    ids = {k: encode(t, text) for k, t in tok.items()}
    if not all(900 <= len(v) <= 1200 for v in ids.values()):
        continue

    def valid(w):
        return not present(w, text) and all(
            set(forms(k, w)).isdisjoint(v) for k, v in ids.items()
        )

    if not valid(r["target"]):
        continue
    opts = [w for w in targets if w != r["target"] and valid(w)]
    if not opts:
        continue
    r["index"] = len(rows)
    r["decoy"] = random.Random(400 + len(rows)).choice(opts)
    r["lengths"] = {k: len(v) for k, v in ids.items()}
    r["forms"] = {k: {w: forms(k, w) for w in [r["target"], r["decoy"]]} for k in tok}
    rows.append(r)
    if len(rows) == 100:
        break
assert len(rows) == 100
print("pool before tokenizer audit", len(population), "selected", len(rows))
print(collections.Counter(r["target"] for r in rows))
for k in tok:
    z = [r["lengths"][k] for r in rows]
    print(k, min(z), statistics.mean(z), max(z))
out = Path("cases.json")
out.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
print(hashlib.sha256(out.read_bytes()).hexdigest())
