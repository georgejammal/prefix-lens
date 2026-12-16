"""Run local consistency checks on the paired input and model records."""

import unittest

from compare import (
    LENSES,
    MODELS,
    TASKS,
    D,
    cohorts,
    grades_summary,
    js,
    load_model,
    parity,
    sensitivity,
    starts,
    whole,
)


class Audit(unittest.TestCase):
    def test_rules(self):
        self.assertTrue(starts(" 2", "20"))
        self.assertFalse(starts(" ", "20"))
        self.assertFalse(starts("<em>", "death"))
        self.assertFalse(whole(" 2 ", "20"))
        self.assertTrue(whole(" 20.", "20"))
        self.assertFalse(whole(" 201", "20"))
        self.assertTrue(whole(" <em>death</em>", "death", True))
        self.assertFalse(whole(" deathly", "death", True))
        self.assertFalse(whole(" the death", "death", True))
        self.assertFalse(whole(" <i>other</i> death", "death", True))

    def test_inputs(self):
        for m in MODELS:
            rows = js(D / (m + "-inputs.json"))
            self.assertEqual(len(rows), 551)
            self.assertEqual(sum(x["space"] for x in rows), 254)
            self.assertEqual(sum(x["read_changed"] for x in rows), 157)
            for x in rows:
                self.assertFalse(x["excluded"] and (x["old_test"] or x["old_math"]))
                self.assertEqual(
                    x["read_changed"], x["space"] and x["task"] != "poetry"
                )
                if x["space"] and x["target"]:
                    self.assertEqual(x["raw_boundary"], x["target"].isdigit())
                    self.assertTrue(x["trim_boundary"])

    def check_model(self, m):
        rows = load_model(m)
        status = parity(rows)
        self.assertEqual(status["prompts"], 551)
        self.assertEqual(status["distinct_checks"], 607)
        self.assertEqual(status["generated"], 607)
        self.assertEqual(status["tests"], {"gemma": 243, "olmo": 227, "qwen": 329}[m])
        protocols = list(sensitivity(rows))
        self.assertEqual(protocols[0]["n"], status["tests"])
        self.assertEqual(protocols[1]["n"], status["tests"])
        self.assertEqual(protocols[0]["tasks"], 4 if m == "gemma" else 5)
        self.assertEqual(protocols[-2]["n"], protocols[-1]["n"])
        self.assertEqual(protocols[-2]["tasks"], 5)
        self.assertEqual(protocols[-1]["tasks"], 5)
        self.assertTrue(
            all(
                abs((r["prefix"] - r["jpp"]) - r["gain_pp"]) < 0.0002 for r in protocols
            )
        )
        for task in TASKS:
            rr = [r for r in rows if r["task"] == task]
            cs = cohorts(rr)
            for r in cs["all"]:
                self.assertFalse(r["excluded"])
                for k in LENSES:
                    for mode in ["raw", "trim"]:
                        self.assertTrue(0 <= r[mode + "_" + k] <= 1)
                    if not r["read_changed"]:
                        self.assertEqual(
                            r["raw_" + k + "_ranks"], r["trim_" + k + "_ranks"]
                        )
            if rr[0]["target"] is None:
                self.assertEqual(cs["all"], cs["raw"])
                self.assertEqual(cs["raw"], cs["trim"])
                continue
            g = grades_summary(rr)
            self.assertEqual(
                g["gained"] + g["lost"],
                sum(r["raw_grade"] != r["trim_grade"] for r in rr),
            )
            self.assertTrue(
                all(r["space"] or r["raw_pred_id"] == r["trim_pred_id"] for r in rr)
            )
            self.assertTrue(all(r["raw_grade"] and r["trim_grade"] for r in cs["both"]))

    def test_olmo(self):
        self.check_model("olmo")

    def test_qwen(self):
        self.check_model("qwen")

    def test_gemma(self):
        self.check_model("gemma")


if __name__ == "__main__":
    unittest.main()
