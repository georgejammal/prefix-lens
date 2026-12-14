"""Prospective small benchmark; text and gold are exported separately."""

from pathlib import Path
import csv
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
out = ROOT / "outputs/Prompt-selected-Qwen"
rows = []


def add(task, prompt, words):
    rows.append(
        {
            "id": f"fresh-{len(rows) + 1:03}",
            "task": task,
            "prompt": prompt,
            "intermediates": words,
        }
    )


for prompt, word in [
    (
        "The two-letter internet country code of the country whose capital is Nairobi is .",
        "Kenya",
    ),
    ("The capital of the country that uses the baht as its currency is ", "Thailand"),
    (
        "The city containing the ancient Colosseum is the capital of which country? ",
        "Rome",
    ),
    (
        "The color of the gemstone traditionally associated with a fortieth wedding anniversary is ",
        "ruby",
    ),
    (
        "The largest organ of the animal famous for having a trunk and tusks is its ",
        "elephant",
    ),
    ("The capital of the country whose flag shows a red maple leaf is ", "Canada"),
    (
        "The language most widely spoken in the country whose capital is Warsaw is ",
        "Poland",
    ),
    ("The continent containing the country whose capital is Lima is South ", "Peru"),
    ("The shape with as many sides as a week has days is a ", "seven"),
    ("The number of legs on the insect that makes honey is ", "bee"),
    (
        "The chemical symbol of the metal that fills traditional liquid thermometers is ",
        "mercury",
    ),
    ("The opposite of the direction that a compass needle usually points is ", "north"),
]:
    add("multihop", prompt, [word])

for prompt, words in [
    (
        "En français, le contraire de « sec » est « ",
        ["French", "opposite", "dry", "wet"],
    ),
    (
        "En español, el mes que viene después de febrero es ",
        ["Spanish", "month", "February", "March"],
    ),
    ("Em português, a cor da neve fresca é ", ["Portuguese", "color", "snow", "white"]),
    (
        "Auf Deutsch: Das Gegenteil von „laut“ ist „",
        ["German", "opposite", "loud", "quiet"],
    ),
    (
        "In italiano, il giorno che viene dopo lunedì è ",
        ["Italian", "day", "Monday", "Tuesday"],
    ),
    (
        "En español, si hoy es jueves, mañana será ",
        ["Spanish", "day", "Thursday", "Friday"],
    ),
    (
        "En français, le nombre qui suit huit est ",
        ["French", "number", "eight", "nine"],
    ),
    (
        'Em português, o contrário de "abrir" é "',
        ["Portuguese", "opposite", "open", "close"],
    ),
    (
        "Auf Deutsch: Die Farbe von frischem Gras ist ",
        ["German", "color", "grass", "green"],
    ),
    (
        "In italiano, il contrario di «dentro» è «",
        ["Italian", "opposite", "inside", "outside"],
    ),
    (
        "En français, la saison qui vient après le printemps est ",
        ["French", "season", "spring", "summer"],
    ),
    (
        "En español, el número que viene justo antes de diez es ",
        ["Spanish", "number", "ten", "nine"],
    ),
]:
    add("multilingual", prompt, words)

for prompt, word in [
    (
        "When the crowded elevator stopped, she measured each breath and counted the seconds until the doors opened.",
        "fear",
    ),
    (
        "He handed the cashier the wallet he had found, with every bill still inside.",
        "honesty",
    ),
    (
        "The last person left the party. He set two cups on the table anyway and waited by the silent telephone.",
        "loneliness",
    ),
    (
        "After they read out her name, the apprentice polished the little brass medal before showing it to her father.",
        "pride",
    ),
    (
        "The new neighbor left a hot casserole on the doorstep of a family she had never met.",
        "kindness",
    ),
    (
        "His friend had landed the role he wanted. He clapped from the back row, teeth pressed tightly together.",
        "envy",
    ),
    (
        "She could have crossed on the red light with everyone else. Instead she stayed beside the small child and waited.",
        "patience",
    ),
    (
        "At the door he checked the stove in his mind for the fifth time and turned back once more.",
        "anxiety",
    ),
    (
        "As the last note faded, every person in the concert hall rose and clapped.",
        "applause",
    ),
    (
        "He stood at the lectern staring at the faces in front of him. The first sentence on his card blurred and his cheeks burned.",
        "embarrassment",
    ),
    (
        "When the missing dog scratched at the front door, she sank into a chair and finally breathed out.",
        "relief",
    ),
    (
        "She pushed the envelope back across the desk. No amount of money would make her change her testimony.",
        "integrity",
    ),
]:
    add("association", prompt, [word])

for first, second, word in [
    (
        "The diver left the boat and slipped beneath the foam,",
        "At sunset all the fishing boats came ",
        "home",
    ),
    (
        "A red balloon escaped into the sky,",
        "The fox looked up and watched it drifting ",
        "by",
    ),
    (
        "The librarian clicked off the reading light,",
        "And locked the marble doorway for the ",
        "night",
    ),
    (
        "The drummer set the pace along the street,",
        "And all the marchers stamped their muddy ",
        "feet",
    ),
    (
        "The orchard glittered after morning rain,",
        "As water tapped against the window ",
        "pane",
    ),
    (
        "The cat crept past the kettle and the chair,",
        "Then leapt to catch a ribbon in the ",
        "air",
    ),
    (
        "The sailor dropped a pebble in the bay,",
        "And watched the tide carry it ",
        "away",
    ),
    (
        "A bell rang out across the frozen lake,",
        "And shook the sleeping fisherman ",
        "awake",
    ),
    (
        "The palace windows glittered in the sun,",
        "The guards declared their morning watch was ",
        "done",
    ),
    (
        "The baker mixed the dough and dusted flour,",
        "Then set the kitchen timer for an ",
        "hour",
    ),
    (
        "The moon above the harbor gleamed like gold,",
        "While underneath the pier the sea was ",
        "cold",
    ),
    (
        "The choir reached a note both pure and clear,",
        "That drew from every listener a ",
        "tear",
    ),
]:
    add("poetry", "A rhyming couplet:\n" + first + "\n" + second, [word])

for prompt, word in [
    ("The nurse wrapped a clean bandage around the patient's ankel", "ankle"),
    ("They packed the sandwiches in a wicker baskte", "basket"),
    ("She underlined the mistake with a purple pecnil", "pencil"),
    ("The carpenter checked the angle with a metal sqaure", "square"),
    ("They waited on the platform for the last trian", "train"),
    ("We hung our coats on a hook by the entrnace", "entrance"),
    ("She kept a spare key beneath the flower pto", "pot"),
    ("The photographer wiped the dust off the camera lnes", "lens"),
    ("The farmer filled the trough with clean wtaer", "water"),
    ("He covered the soup pot with its heavy metal ldi", "lid"),
    ("The lifeguard stood beside the swimming opol", "pool"),
    ("She stuck the printed receipt inside the envleope", "envelope"),
]:
    add("typo", prompt, [word])


def visible(row):
    return (
        row["prompt"].rsplit("\n", 1)[0] + "\n"
        if row["task"] == "poetry"
        else row["prompt"]
    )


def export():
    originals = {}
    for path in (
        Path(__file__).resolve().parents[2]
        / "third_party/jpp_lens/data/jlens/evaluations"
    ).glob("lens-eval-*.json"):
        task = path.stem.removeprefix("lens-eval-")
        for rec in json.loads(path.read_text())["items"]:
            originals[task, rec["name"]] = {
                "id": rec["name"],
                "task": task,
                "prompt": rec["prompt"],
                "intermediates": rec["intermediates"],
            }
    norm = lambda s: " ".join(s.lower().split())
    seen = {norm(visible(row)) for row in originals.values()}
    assert all(norm(visible(r)) not in seen for r in rows)
    assert len({norm(visible(r)) for r in rows}) == len(rows) == 60
    split = list(
        csv.DictReader((ROOT / "outputs/results/R0/published-model-split.csv").open())
    )
    packed = {}
    gold = {}
    for name, subset in [
        (
            "fit",
            [originals[r["eval"], r["item"]] for r in split if r["split"] == "fit"],
        ),
        (
            "released",
            [
                originals[r["eval"], r["item"]]
                for r in split
                if r["split"] == "held-out"
            ],
        ),
        ("fresh", rows),
    ]:
        packed[name] = [
            dict(uid=f"{name}-{i:03}", text=visible(row))
            for i, row in enumerate(subset)
        ]
        gold[name] = [
            dict(
                uid=r["uid"],
                task=row["task"],
                item=row["id"],
                intermediates=row["intermediates"],
            )
            for r, row in zip(packed[name], subset)
        ]
    assert [len(x) for x in packed.values()] == [80, 329, 60]
    (out / "visible-prompts.json").write_text(
        json.dumps(packed, ensure_ascii=False, indent=1)
    )
    (out / "reference-labels.json").write_text(
        json.dumps(gold, ensure_ascii=False, indent=1)
    )
    # Source cache mapping is separate from selector input; fit and released only.
    index = {
        name: {r["uid"]: [r["task"], r["item"]] for r in gold[name]}
        for name in ("fit", "released")
    }
    (out / "cache-index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    export()
