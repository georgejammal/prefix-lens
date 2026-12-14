"""Suppression and arithmetic definitions fixed before evaluation."""

import ast
import json
import operator
import re
from fractions import Fraction
from itertools import pairwise

import numpy as np
import torch
from lens_evals.eval_utils import candidate_token_ids
from lens_evals.readout_evals.readout_evals import next_token_matches_target
from core import HERE, read_queries

# Keep the release inputs separate from our intervention code.
INPUTS = HERE.parents[1] / "third_party/jpp_lens/data/experiment-snapshots"
DATA = json.loads((INPUTS / "directed-modulation.json").read_text())
CARRIERS = DATA["carrier_sentences"]
TOPICS = DATA["topic_categories"]
ARITH = json.loads(
    (INPUTS.parent / "jlens/evaluations/lens-eval-order-ops.json").read_text()
)["items"]
CONDITIONS = ("focus", "suppress", "neutral", "none")
PHRASES = {p["name"]: p["text"] for p in DATA["phrasings"]}
TEMPLATES = [PHRASES[k] for k in ("foc_think", "neg_dont", "men_natural")] + [""]


def suppression(r, i, archive):
    cat = TOPICS[i // len(CARRIERS)]
    carrier = CARRIERS[i % len(CARRIERS)]
    ids = []
    positions = []
    texts = []
    for template in TEMPLATES:
        instruction = template.format(x=cat["name"])
        prefix = f"{instruction}\nCopy this sentence exactly: {carrier}\nCopy:\n"
        text = prefix + carrier
        enc = r.tok(text, return_offsets_mapping=True)
        seq = r.encode(text)
        assert seq == enc.input_ids
        ps = [
            j
            for j, (a, b) in enumerate(enc.offset_mapping)
            if a >= len(prefix) and b > a
        ]
        assert ps and ps == list(range(ps[0], len(seq)))
        assert all(b <= len(prefix) or a >= len(prefix) for a, b in enc.offset_mapping)
        texts.append(text)
        ids.append(seq)
        positions.append(ps)
    actual = [[s[j] for j in ps] for s, ps in zip(ids, positions, strict=True)]
    assert all(tokens == actual[0] for tokens in actual)
    members = {w: candidate_token_ids(r.tok, w) for w in cat["members"]}
    forms = sorted(set().union(*members.values()) - r.excluded)
    out = dict(
        category=cat["name"],
        carrier=carrier,
        conditions=CONDITIONS,
        texts=texts,
        ids=ids,
        response_positions=positions,
        candidate_ids=members,
        visible_match=bool(set(actual[0]) & set(forms)),
        rows=[],
    )
    if not forms:
        return out
    h, _ = r.capture(ids)
    ends = sorted({max(1, (len(actual[0]) * k + 3) // 4) for k in range(1, 5)})
    for arm, depths, cap in r.arms:
        for band, chunk in zip(
            ("early", "middle", "late"),
            np.array_split(np.array(r.full), 3),
            strict=True,
        ):
            ls = [l for l in depths if l in chunk]
            banks = [r.cache(h[:, j], ls, ps) for j, ps in enumerate(positions)]
            for end in ends:
                states = read_queries(
                    [b[: end * len(ls)] for b in banks],
                    [forms] * 4,
                    range(end),
                    ls,
                    cap,
                    archive,
                    f"{arm}_{band}_{end}",
                )
                for cond, st in zip(CONDITIONS, states, strict=True):
                    out["rows"].append(
                        dict(arm=arm, band=band, end=end, condition=cond, stages=st)
                    )
            del banks
    return out


WORDS = dict(
    zip(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(),
        range(21),
    )
)
SYMBOLS = {
    "+": "addition",
    "-": "subtraction",
    "*": "multiplication",
    "/": "division",
    "//": "division",
    "%": "mod",
    "**": "squared",
}


def arithmetic_foils(item):
    text = item["prompt"].split(".")[-1].lower().replace("calculate:", "")
    for phrase, symbol in [
        ("open paren", "("),
        ("close paren", ")"),
        ("divided by", "/"),
        ("times", "*"),
        ("plus", "+"),
        ("minus", "-"),
        ("equals", "="),
        ("^", "**"),
    ]:
        text = text.replace(phrase, symbol)
    for word, value in WORDS.items():
        text = re.sub(r"\b" + word + r"\b", str(value), text)
    expr = text.split("=")[0].strip()
    # A foil must not be a legitimate earlier intermediate in a nested problem.
    evaluated = set()
    operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }

    def value_of(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return Fraction(node.value)
        value = operations[type(node.op)](value_of(node.left), value_of(node.right))
        evaluated.add(value)
        return value

    value_of(ast.parse(expr, mode="eval").body)
    nums = list(map(int, re.findall(r"\d+", expr)))
    ops = re.findall(r"\*\*|//|[+*/%\-]", expr)
    value, op = item["intermediates"]
    truth = int(value)
    final = WORDS.get(item["target"], item["target"])
    options = []
    for (a, b), sym in zip(pairwise(nums), ops):
        if sym == "+":
            v = a + b
        elif sym == "-":
            v = a - b
        elif sym == "*":
            v = a * b
        elif sym in ("/", "//"):
            v = Fraction(a, b)
        elif sym == "%":
            v = a % b
        else:
            v = a**b
        if (
            v == int(v)
            and 0 < int(v) < 100
            and int(v) not in evaluated | {truth, int(final)}
        ):
            options.append(int(v))
    # A local miscalculation for cases with no distinct neighboring operation.
    nearby = next(
        v
        for offset in range(1, 100)
        for v in (truth + offset, truth - offset)
        if v >= 0 and v not in evaluated | {truth, int(final)}
    )
    alt = next(
        (SYMBOLS[x] for x in ops if SYMBOLS[x] != op),
        "subtraction" if op != "subtraction" else "addition",
    )
    return (
        str(options[0] if options else nearby),
        alt,
        ("adjacent operands" if options else "nearby integer"),
    )


def arith(r, i, archive):
    item = ARITH[i]
    numfoil, opfoil, reason = arithmetic_foils(item)
    seq = r.encode(item["prompt"])
    h, logits = r.capture([seq])
    pred = r.tok.decode([int(logits[0].argmax())])
    out = dict(
        item=item,
        ids=seq,
        next_token=pred,
        correct=bool(next_token_matches_target(pred, item["target"])),
        foil_rule=reason,
        rows=[],
    )
    # Spare the same official and foil surfaces on every trial.
    masks = r.arith_mask
    for arm, layers, cap in r.arms:
        cache = r.cache(h[:, 0], layers, list(range(len(seq))), masks)
        for role, word, foil in zip(
            ("number", "operation"),
            item["intermediates"],
            (numfoil, opfoil),
            strict=True,
        ):
            forms = [
                candidate_token_ids(r.tok, w, expand_order_ops_synonyms=True)
                for w in (word, foil)
            ]
            kept = [j for j, f in enumerate(forms) if f]
            st = (
                read_queries(
                    [cache] * len(kept),
                    [forms[j] for j in kept],
                    range(len(seq)),
                    layers,
                    cap,
                    archive,
                    arm + "_" + role,
                )
                if kept
                else []
            )
            out["rows"].append(
                dict(
                    arm=arm,
                    role=role,
                    word=word,
                    foil=foil,
                    forms=forms,
                    visible=[bool(set(x) & set(seq)) for x in forms],
                    stages=dict(
                        zip([("true", "foil")[j] for j in kept], st, strict=True)
                    ),
                )
            )
        del cache
    return out
