"""Integrity checks over existing data. No training, generation or checkpoint download."""

import csv
import hashlib
import json
import unittest
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
BUDGET = {"olmo": 31, "qwen": 63, "gemma": 59}
COLUMNS = {"J++": "jpp_rank", "Prefix Lens": "prefix_lens_rank"}


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def data(model, name):
    return json.loads((ROOT / "benchmark" / model / (name + ".json")).read_text())


class MatchedResults(unittest.TestCase):
    def test_fixed_bank(self):
        for model, count in BUDGET.items():
            heads = data(model, "heads")
            self.assertEqual(len(heads), count)
            self.assertEqual(len(set(map(tuple, heads))), count)
            self.assertEqual(
                len({j for j, _ in heads}), {"olmo": 19, "qwen": 13, "gemma": 26}[model]
            )
            self.assertTrue(all(0 <= j < count and h >= 0 for j, h in heads))
            if model == "qwen":
                self.assertTrue(all(j % 4 == 3 for j, _ in heads))
            meta = json.loads((ROOT / "weights" / f"{model}.json").read_text())
            self.assertEqual(meta["projections"], count)
            self.assertEqual(meta["rank"], 96)
            calibration = data(model, "calibration")
            self.assertEqual(
                len(calibration["cases"]), meta["development"] + meta["arithmetic"]
            )
            self.assertTrue(
                set(map(tuple, heads)).isdisjoint(
                    map(tuple, calibration["extra_heads"])
                )
            )
            self.assertTrue(
                {tuple(x["ids"]) for x in data(model, "test")}.isdisjoint(
                    tuple(x["ids"]) for x in calibration["cases"]
                )
            )
            # Hash the files directly so the checks need no ML dependencies.
            weights = ROOT / "weights" / f"{model}.safetensors"
            self.assertEqual(
                hashlib.sha256(weights.read_bytes()).hexdigest(), meta["sha256"]
            )
            with weights.open("rb") as stream:
                header_size = int.from_bytes(stream.read(8), "little")
                header = json.loads(stream.read(header_size))
            shapes = {name: tensor["shape"] for name, tensor in header.items()}
            self.assertEqual(
                shapes,
                {
                    "left.weight": [96, meta["width"]],
                    "right.weight": [96, meta["width"]],
                    "out.weight": [meta["width"], 96],
                },
            )

    def test_recall(self):
        summary = rows(RESULTS / "recall.csv")
        self.assertEqual(len(summary), len(BUDGET) * len(COLUMNS))
        ref = {
            r["model"]: r
            for r in rows(RESULTS / "format-audit-v1/sensitivity.csv")
            if r["protocol"] == "Trimmed filter"
        }
        audit = rows(RESULTS / "format-audit-v1/per_prompt.csv")
        for model, count in BUDGET.items():
            ranks = rows(RESULTS / model / "target_ranks.csv")
            cases = data(model, "test")
            cohort = {
                (r["task"], r["item"]): r
                for r in audit
                if r["model"] == model
                and r["task"] != "order-ops"
                and int(r["n_terms"]) > 0
                and r["excluded"] == "False"
                and (not r["target"] or r["trim_grade"] == "True")
            }
            self.assertEqual(len(cases), int(ref[model]["n"]))
            self.assertEqual(set(cohort), {(c["task"], c["item"]) for c in cases})
            expected = []
            for i, c in enumerate(cases):
                record = cohort[c["task"], c["item"]]
                for j, label in enumerate(c["labels"]):
                    expected.append(
                        (
                            i,
                            c["task"],
                            c["item"],
                            label,
                            int(record["trim_J++_ranks"].split()[j]),
                            int(record["trim_Prefix_ranks"].split()[j]),
                        )
                    )
            self.assertEqual(
                expected,
                [
                    (
                        int(r["index"]),
                        r["task"],
                        r["item"],
                        r["target"],
                        int(r["jpp_rank"]),
                        int(r["prefix_lens_rank"]),
                    )
                    for r in ranks
                ],
            )
            for reader, col in COLUMNS.items():
                (result,) = [
                    r for r in summary if (r["model"], r["reader"]) == (model, reader)
                ]
                self.assertEqual(int(result["projections"]), count)
                self.assertEqual(int(result["targets"]), len(ranks))
                self.assertEqual(int(result["prompts"]), len(cases))
                tasks = defaultdict(lambda: defaultdict(list))
                for row in ranks:
                    tasks[row["task"]][row["index"]].append(int(row[col]) <= 10)
                self.assertEqual(len(tasks), 5)
                task_means = []
                for task, groups in tasks.items():
                    score = 100 * mean(mean(v) for v in groups.values())
                    self.assertAlmostEqual(score, float(result[task]))
                    task_means.append(score)
                macro = mean(task_means)
                self.assertAlmostEqual(macro, float(result["macro"]))
                source = "jpp" if reader == "J++" else "prefix"
                self.assertAlmostEqual(macro, float(ref[model][source]), delta=0.000051)
                if source == "prefix":
                    self.assertAlmostEqual(
                        float(result["gain_pp"]),
                        float(ref[model]["gain_pp"]),
                        delta=0.000051,
                    )

    def test_controls(self):
        for model, count in BUDGET.items():
            records = defaultdict(list)
            for r in rows(RESULTS / model / "control_ranks.csv"):
                records[r["reader"], r["group"], r["task"]].append(r)
            for ref in rows(RESULTS / "controls.csv"):
                if ref["model"] != model:
                    continue
                self.assertIn(ref["reader"], COLUMNS)
                self.assertEqual(int(ref["projections"]), count)
                section = records.pop((ref["reader"], ref["split"], ref["task"]))
                inputs = [
                    c for c in data(model, ref["split"]) if c["task"] == ref["task"]
                ]
                self.assertEqual(
                    [x["item"] for x in inputs], [r["item"] for r in section]
                )
                self.assertEqual(len(section), int(ref["total"]))
                self.assertEqual(
                    sum(int(r["target_rank"]) <= 10 for r in section), int(ref["hit"])
                )
                # A missing alternative removes only the head-to-head comparison.
                comparable = [r for r in section if r["foil_rank"]]
                self.assertEqual(len(comparable), int(ref["both_scorable"]))
                wins, strict = [], []
                for r in comparable:
                    a, b = int(r["target_rank"]), int(r["foil_rank"])
                    wins.append(a <= 10 and a <= b)
                    strict.append(a <= 10 and a < b)
                    self.assertEqual(wins[-1], bool(int(r["win10"])))
                self.assertEqual(sum(wins), int(ref["win10"]))
                self.assertEqual(sum(strict), int(ref["strict_win10"]))
                self.assertEqual(sum(wins) - sum(strict), int(ref["tie10"]))
                if ref["pairs"]:
                    self.assertEqual(len(comparable), 2 * int(ref["pairs"]))
                    for a, b in zip(comparable[::2], comparable[1::2], strict=True):
                        self.assertEqual(
                            (a["target"], a["foil"]), (b["foil"], b["target"])
                        )
                        if ref["split"] == "same_test":
                            self.assertEqual(a["answer"], b["answer"])
                    for flags, name in [
                        (wins, "switched_in10"),
                        (strict, "strict_switched_in10"),
                    ]:
                        self.assertEqual(
                            sum(
                                a and b
                                for a, b in zip(flags[::2], flags[1::2], strict=True)
                            ),
                            int(ref[name]),
                        )
            self.assertFalse(records)


if __name__ == "__main__":
    unittest.main()
