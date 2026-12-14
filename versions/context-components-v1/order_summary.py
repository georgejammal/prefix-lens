"""Consolidate transfer, composition and clean scores for all tested prompt wordings."""

from routing_stats import root, read
from review import OUT, save
import transfer_summary, cross_summary
import csv
import io, contextlib


def main():
    info = read(root / "wording.json")
    rows = []
    for k, s in info["candidates"].items():
        for n, z in s.items():
            rows.append(
                dict(template=k, chosen=k in info["choices"].values(), question=n, **z)
            )
    save("olmo-wording.csv", rows)
    for folder in ["city_first", "task_first"]:
        print("Processing", folder)

        def write(prefix, data):
            return save(prefix.replace("olmo-", f"olmo-{folder}-"), data)

        transfer_summary.root = root / folder
        cross_summary.root = root / folder
        transfer_summary.save = write
        cross_summary.save = write
        with contextlib.redirect_stdout(io.StringIO()):
            cross_summary.main()
            transfer_summary.main()
        results = list(csv.DictReader((OUT / f"olmo-{folder}-transfer.csv").open()))
        print("Transfer, clean answers correct")
        for g in results:
            if g["cohort"] == "paired":
                print(g["question"], g["method"], g["hits"], g["tests"], g["greedy"])
        results = list(
            csv.DictReader((OUT / f"olmo-{folder}-recombination-summary.csv").open())
        )
        print("Two-donor composition")
        for g in results:
            if g["cohort"] == "all_clean" and g["policy"] in (
                "TCC",
                "TTC",
                "TCT",
                "ePP",
                "ePS",
                "eSS",
                "ePC",
                "eCP",
                "eTC",
                "eCT",
                "TPP",
                "BPP",
                "CPP",
                "eBB",
                "eCC",
                "eTT",
            ):
                print(g["policy"], g["hits"], g["n"], g["exact"])


if __name__ == "__main__":
    main()
