"""Derive the English animal list from the fixed WordNet 3.0 noun class."""

from pathlib import Path
from zipfile import ZipFile
import json, hashlib, sys

DATA = Path(__file__).parent / "srcdata"


def build(path):
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59"
    )
    with ZipFile(path) as z:
        data = z.read("wordnet/data.noun").decode()
        (DATA / "WordNet-LICENSE.txt").write_bytes(z.read("wordnet/LICENSE"))
    words = set()
    for raw in data.splitlines():
        if not raw or not raw[0].isdigit():
            continue
        v = raw.split()
        if v[1] != "05":
            continue
        for lemma in v[4 : 4 + 2 * int(v[3], 16) : 2]:
            if lemma.isascii() and lemma.isalpha():
                words.add(lemma.lower())
    (DATA / "animals.json").write_text(json.dumps(sorted(words), indent=1) + "\n")
    print(len(words), "animal lemmas")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
