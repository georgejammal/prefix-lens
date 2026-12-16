"""Join the *same* sentence readouts and model-level edits by prompt ID.

This diagnostic is conditional on a good unedited answer. It never chooses
the edited positions or fits the reader on the score of an intervention.
"""

import csv
from analysis import REPORT, save_csv
from collections import defaultdict


def join():
    readout = defaultdict(dict)
    with (REPORT / "voice_trials.csv").open() as f:
        for x in csv.DictReader(f):
            if (x["training"], x["geometry"], x["selector"], x["split"]) != (
                "active",
                "standard",
                "filtered",
                "active",
            ):
                continue
            k = (x["model"], x["method"], x["pair"])
            readout[k][x["item"]] = int(x["hit"])
    assert all(len(v) == 2 for v in readout.values())
    out = defaultdict(list)
    with (REPORT / "event_trials.csv").open() as f:
        for x in csv.DictReader(f):
            m = x["model"]
            if (m, "Prefix", x["case"]) not in readout:
                continue
            for reader in ["J++", "Prefix", "final"]:
                v = readout[m, reader, x["case"]]
                k = x["case"] + "-" + x["direction"]
                assert k in v
                for gate, value in [
                    ("eligible", "joint"),
                    ("preferred", "joint_relative"),
                ]:
                    if int(x[gate]):
                        out[m, reader, gate, x["arm"], int(all(v.values()))].append(
                            (x["case"], int(x[value]))
                        )
    stats = []
    for (m, reader, gate, arm, both), values in out.items():
        assert len(values) == 2 * len(set(k for k, t in values))
        pairs = defaultdict(list)
        for k, t in values:
            pairs[k].append(t)
        stats.append(
            dict(
                model=m,
                reader=reader,
                subset=gate,
                arm=arm,
                decoded_both=both,
                n=len(values),
                success=sum(v for k, v in values),
                pairs=len(pairs),
                both_directions=sum(all(x) for x in pairs.values()),
            )
        )
    save_csv("decoding_and_edits", stats)
    print("Joint decoding and edits", len(stats))


if __name__ == "__main__":
    join()
