"""Construct answer-matched pairs without consulting the J++ evaluation items."""

import argparse
import hashlib
import itertools
import json
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer

TEMPLATES = {
    "train": [
        (
            "Consider these clues. First clue: {a}. Second clue: {b}. {question} for the {select} clue? Answer:",
            ["first", "second"],
        ),
        (
            "Clue one is '{a}'. Clue two is '{b}'. For clue {select}, {question_lower}? Answer:",
            ["one", "two"],
        ),
        (
            "Left: {a}. Right: {b}. Choose the {select} entry. {question}? Answer:",
            ["left", "right"],
        ),
    ],
    "validation": [
        (
            "Entries in order: (i) {a}. (ii) {b}. With entry {select} in mind, {question_lower}? Answer:",
            ["(i)", "(ii)"],
        )
    ],
    "test": [
        (
            "Two descriptions follow. A: {a}. B: {b}. Focus only on description {select}. {question}? Answer:",
            ["A", "B"],
        )
    ],
}
GEOGRAPHY = {
    "English": {
        "London": "England",
        "Dublin": "Ireland",
        "Canberra": "Australia",
        "Wellington": "New Zealand",
    },
    "Spanish": {
        "Madrid": "Spain",
        "Lima": "Peru",
        "Bogotá": "Colombia",
        "Santiago": "Chile",
        "Quito": "Ecuador",
        "Buenos Aires": "Argentina",
        "Havana": "Cuba",
        "Montevideo": "Uruguay",
    },
    "French": {
        "Paris": "France",
        "Dakar": "Senegal",
        "Libreville": "Gabon",
        "Lomé": "Togo",
    },
    "Arabic": {
        "Cairo": "Egypt",
        "Riyadh": "Saudi Arabia",
        "Amman": "Jordan",
        "Muscat": "Oman",
        "Tunis": "Tunisia",
        "Doha": "Qatar",
    },
    "German": {"Berlin": "Germany", "Vienna": "Austria"},
    "Portuguese": {"Lisbon": "Portugal", "Brasília": "Brazil"},
}
QUESTIONS = {
    "geography": "What is a main language spoken in the country containing this city",
    "initial": "What is the first letter of the English noun described",
    "ending": "What is the last letter of the English noun described",
}
WORDNET_SHA = "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59"


def build(wordnet, tokenizer):
    rng = random.Random(20261206)
    tok = Tokenizer.from_file(str(tokenizer))

    def ids(word):
        forms = {
            s for c in (word, word.capitalize(), word.lower()) for s in (c, " " + c)
        }
        return sorted(
            {
                v[0]
                for s in forms
                if len(v := tok.encode(s, add_special_tokens=False).ids) == 1
            }
        )

    assert hashlib.sha256(wordnet.read_bytes()).hexdigest() == WORDNET_SHA
    words_by_clue = defaultdict(list)
    groups = defaultdict(list)
    reserved = {
        word.lower() for entries in GEOGRAPHY.values() for word in entries.values()
    }
    with zipfile.ZipFile(wordnet) as source:
        synsets = {}
        for line in source.read("wordnet/data.noun").decode().splitlines():
            if not line[0].isdigit():
                continue
            data, gloss = line.split("|", 1)
            fields = data.split()
            n = int(fields[3], 16)
            ptr = 4 + 2 * n
            links = fields[ptr + 1 : ptr + 1 + 4 * int(fields[ptr])]
            parent = next(
                (links[k + 1] for k in range(0, len(links), 4) if links[k] == "@"), None
            )
            synsets[fields[0]] = (
                fields[4].replace("_", " "),
                parent,
                gloss.split(";")[0].strip(),
            )
        for line in source.read("wordnet/index.sense").decode().splitlines():
            key, offset, sense, freq = line.split()
            word, part = key.split("%")
            if (
                not part.startswith("1:")
                or sense != "1"
                or int(freq) < 2
                or word in reserved
                or not re.fullmatch("[a-z]{3,16}", word)
            ):
                continue
            name, parent, clue = synsets[offset]
            if name.lower() != word or not parent or not 4 <= len(clue.split()) <= 25:
                continue
            if not ids(word) or word in ("first", "second", "left", "right"):
                continue
            words_by_clue[clue].append(word)
    words = sorted(
        (values[0], clue) for clue, values in words_by_clue.items() if len(values) == 1
    )
    rng.shuffle(words)
    for split, subset in [
        ("train", words[:840]),
        ("validation", words[840:1000]),
        ("test", words[1000:1240]),
    ]:
        for word, clue in subset:
            groups[(split, "initial", word[0].upper())].append((word, clue))
            groups[(split, "ending", word[-1].upper())].append((word, clue))
    for language, entries in GEOGRAPHY.items():
        split = {"Portuguese": "test", "German": "validation"}.get(language, "train")
        groups[(split, "geography", language)] = [
            (w, c) for c, w in entries.items() if ids(w)
        ]
    rows = []
    used_prompts = set()
    for (split, family, answer), entries in sorted(groups.items()):
        if len(entries) < 2:
            continue
        rng.shuffle(entries)
        if family == "geography":
            combinations = list(itertools.combinations(entries, 2))
        else:
            # A ring gives every eligible word two partners without quadratic growth.
            combinations = (
                list(zip(entries, entries[1:] + entries[:1]))
                if len(entries) > 2
                else [tuple(entries)]
            )
        for (w1, c1), (w2, c2) in combinations:
            template, selectors = rng.choice(TEMPLATES[split])
            pair_rows = []
            for first, second in [((w1, c1), (w2, c2)), ((w2, c2), (w1, c1))]:
                pair = f"{family}|{answer}|{first[0]}|{second[0]}"
                for j, (target, other) in enumerate(
                    [(first[0], second[0]), (second[0], first[0])]
                ):
                    question = QUESTIONS[family]
                    prompt = template.format(
                        a=first[1],
                        b=second[1],
                        question=question,
                        question_lower=question[:1].lower() + question[1:],
                        select=selectors[j],
                    )
                    pair_rows.append(
                        dict(
                            split=split,
                            family=family,
                            pair=pair,
                            side=j,
                            prompt=prompt,
                            target=target,
                            other=other,
                            answer=answer,
                            target_ids=ids(target),
                            other_ids=ids(other),
                            answer_ids=ids(answer),
                        )
                    )
            if any(
                re.search(r"\b" + re.escape(w) + r"\b", row["prompt"], re.I)
                for row in pair_rows
                for w in (w1, w2)
            ):
                continue
            if any(row["prompt"] in used_prompts for row in pair_rows):
                continue
            used_prompts.update(row["prompt"] for row in pair_rows)
            rows.extend(pair_rows)
    assert len({r["prompt"] for r in rows}) == len(rows)
    names = [{r["target"].lower() for r in rows if r["split"] == s} for s in TEMPLATES]
    assert all(x.isdisjoint(y) for x, y in itertools.combinations(names, 2))
    for split in TEMPLATES:
        print(
            split,
            sum(r["split"] == split for r in rows),
            len({r["target"] for r in rows if r["split"] == split}),
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("wordnet", "tokenizer", "out"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    args.out.write_text(
        "".join(
            json.dumps(r, ensure_ascii=False) + "\n"
            for r in build(args.wordnet, args.tokenizer)
        )
    )
