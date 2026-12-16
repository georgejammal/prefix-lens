"""Rebuild alphabetical-option labels and strict accuracy from each event and its twin."""

from compare import *


def verify():
    table = pd.read_csv(TAB / "binding.csv").set_index(
        ["model", "group", "lens", "condition"]
    )
    pred = pd.read_csv(TAB / "binding-predictions.csv")
    for (model, group, lens), d in pred.groupby(["model", "group", "lens"]):
        events = (
            prompts[224:]
            if group == "main"
            else json.loads((HERE / "transfer-prompts.json").read_text())
        )
        d = d.sort_values("id")
        assert len(d) == 528 and d.id.tolist() == list(range(224, 752))
        assert (d.country_x < d.country_y).all()
        true = np.array(
            [1 if t["names"][t["rev"]] == min(t["names"]) else -1 for t in events]
        )
        assert np.array_equal(true, d.answer_sign)
        assert np.allclose(d.joint, d.order * d.source)
        for tag, metric in [
            ("direct", "direct"),
            ("joint", "joint"),
            ("logits_only", "two stage logits"),
            ("text_only", "joint text"),
            ("asked", "joint after questions"),
        ]:
            hit = d[tag].values * true > 0
            partner = np.arange(528) ^ (1 if group == "main" else 3)
            correct = 100 * hit.mean()
            both = 100 * (hit & hit[partner]).mean()
            assert np.isclose(correct, table.loc[(model, group, lens, metric), "value"])
            assert np.isclose(
                both, table.loc[(model, group, lens, metric + " strict"), "value"]
            )
    print(
        "Validated all direct and two-step scores and opposite-role tests from the event record."
    )


if __name__ == "__main__":
    verify()
