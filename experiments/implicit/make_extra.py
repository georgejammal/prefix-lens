"""Freeze all additional readout items without consulting model predictions."""

import json, re
from pathlib import Path
from collections import Counter

D = Path(__file__).resolve().parent / "srcdata"


def save(name, rows):
    (D / name).write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n")


# Translations are paired antonyms. Both directions tested per lexical pair.
lex = """hot cold|caliente frío|chaud froid|heiß kalt|caldo freddo
big small|grande pequeño|grand petit|groß klein|grande piccolo
fast slow|rápido lento|rapide lent|schnell langsam|veloce lento
young old|joven viejo|jeune vieux|jung alt|giovane vecchio
rich poor|rico pobre|riche pauvre|reich arm|ricco povero
high low|alto bajo|haut bas|hoch niedrig|alto basso
open closed|abierto cerrado|ouvert fermé|offen geschlossen|aperto chiuso
easy difficult|fácil difícil|facile difficile|einfach schwierig|facile difficile
happy sad|feliz triste|heureux triste|glücklich traurig|felice triste
full empty|lleno vacío|plein vide|voll leer|pieno vuoto
clean dirty|limpio sucio|propre sale|sauber schmutzig|pulito sporco
strong weak|fuerte débil|fort faible|stark schwach|forte debole
long short|largo corto|long court|lang kurz|lungo corto
hard soft|duro blando|dur mou|hart weich|duro morbido
wet dry|mojado seco|mouillé sec|nass trocken|bagnato asciutto
true false|verdadero falso|vrai faux|wahr falsch|vero falso
early late|temprano tarde|tôt tard|früh spät|presto tardi
near far|cerca lejos|près loin|nah fern|vicino lontano
inside outside|dentro fuera|dedans dehors|innen außen|dentro fuori
always never|siempre nunca|toujours jamais|immer nie|sempre mai"""
templates = [
    ("Spanish", "La palabra contraria a «{}» es «"),
    ("French", "Le contraire du mot «{}» est «"),
    ("German", "Das Gegenteil von „{}“ ist „"),
    ("Italian", "Il contrario della parola «{}» è «"),
]


def build():
    assoc = (D / "associations.tsv").read_text().splitlines()
    out = []
    for line in assoc:
        word, a, b = line.split("|")
        for k, prompt in enumerate([a, b]):
            assert word not in prompt.lower()
            out.append(
                dict(
                    task="association",
                    name=f"assoc-{word}-{k}",
                    group=word,
                    prompt=prompt,
                    targets=[word],
                )
            )
    for row in json.loads((D / "hops.json").read_text()):
        out.append(
            dict(
                task="multihop",
                name=row["name"],
                group=row["intermediate"],
                family=row["category"],
                prompt=row["prompt"],
                targets=[row["intermediate"]],
                answer=row["answer"],
            )
        )
    for line in lex.splitlines():
        words, *tr = line.split("|")
        for (lang, frame), pair in zip(templates, tr, strict=True):
            if set(words.split()) & set(pair.split()):
                continue
            for k in range(2):
                x, y = words.split()[k], words.split()[1 - k]
                prompt = frame.format(pair.split()[k])
                targets = [lang, "opposite", x, y]
                assert all(
                    not re.search(r"\b" + s.lower() + r"\b", prompt.lower())
                    for s in targets
                )
                out.append(
                    dict(
                        task="multilingual",
                        group=words,
                        family=lang,
                        name=f"opp-{lang}-{x}",
                        prompt=prompt,
                        targets=targets,
                        answer=pair.split()[1 - k],
                    )
                )
    assert (
        len(set(r["prompt"] for r in out))
        == len(out)
        == len(set(r["name"] for r in out))
    )
    old = set()
    for file in (D.parent.parent / "jpp_lens/data/jlens/evaluations").glob(
        "lens-eval-*.json"
    ):
        for x in json.loads(file.read_text())["items"]:
            old.add(x["prompt"].strip())
    assert not any(r["prompt"].strip() in old for r in out)
    print(Counter(r["task"] for r in out))
    save("extra.json", out)


if __name__ == "__main__":
    build()
