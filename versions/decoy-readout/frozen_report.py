import json
import sys
from pathlib import Path
from statistics import median

from cases import METHODS, RELEASE
from report import main as report


def main(dest):
    report(dest)
    path = dest / "report.json"
    data = json.loads(path.read_text())
    for model, summary in data.items():
        rows = [
            json.loads((dest / model / (case["name"] + ".json")).read_text())
            for case in RELEASE
        ]
        conditioned = {}
        for method in METHODS:
            decoys = [b for row in rows for a, b in [row["ranks"][method]] if a == 1]
            conditioned[method] = dict(
                true_rank_one=len(decoys),
                decoy_in_top10=sum(rank <= 10 for rank in decoys),
                median_decoy_rank=median(decoys) if decoys else None,
            )
        summary["when_target_first"] = conditioned
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
