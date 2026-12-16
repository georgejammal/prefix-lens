"""Filter saved top-ten lists with a complete country vocabulary. No test labels."""

from pathlib import Path
import json

HERE = Path(__file__).parent
all_names = json.loads((HERE / "srcdata/countries.json").read_text())
assert len(all_names) == 252
allowed = {name.lower() for name in all_names.values()}


def retell(pred, distinct=True, allowed=allowed):
    # Process the clauses in order of appearance. The action decoder has
    # already ordered its noun lists by grammatical role, hence undo that here.
    a, b = pred["subject10"], pred["object10"]
    if pred["reverse"]:
        a, b = b, a
    x = next((t for t in a if t in allowed), None)
    y = next((t for t in b if t in allowed and (not distinct or t != x)), None)
    if pred["reverse"]:
        x, y = y, x
    return [x, pred["words"][1], y]
