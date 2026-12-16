"""Reconcile the paired dataset, the raw scores and the figures independently."""

from compare import *
from stimuli import generate
from transfer import generate as changed
from scipy.stats import rankdata


def verify():
    assert generate() == prompts
    hard = changed()
    assert hard == json.loads((HERE / "transfer-prompts.json").read_text())
    assert len(set(v["event"] for v in hard + prompts)) == 1280
    assert {nm for s in prompts[:224] for nm in s["names"]}.isdisjoint(
        {nm for s in hard for nm in s["names"]}
    )
    for jj, r in enumerate(hard):
        d = hard[jj ^ 3]
        assert (
            d["rev"] != r["rev"]
            and d["cities"] == r["cities"]
            and d["questions"] == r["questions"]
        )
        assert (
            r["event"].rsplit(". ", 1)[1].split()[1]
            == d["event"].rsplit(". ", 1)[1].split()[1]
        )
    rows = []
    for kind in names:
        for group in ["main", "transfer"]:
            meta, rr, data = pack(kind, group)
            base = RAW / kind if group == "main" else OUT / "transfer" / kind
            first = 0 if group == "main" else 224
            inputs = json.loads((base / "inputs.json").read_text())
            assert len(inputs) == (752 - first) * 3
            indexed = {(t["i"], t["stage"]): t for t in inputs}
            assert len(indexed) == len(inputs)
            for i in range(first, 752):
                b = indexed[i, 0]
                for j in range(3):
                    v = indexed[i, j]
                    assert (
                        v["ids"][: len(b["ids"])] == b["ids"]
                        and v["spans"] == b["spans"]
                    )
                    assert not set(v["ids"]).intersection(
                        v["groups"][0] + v["groups"][1]
                    )
                    assert not set(v["groups"][0]).intersection(v["groups"][1])
                    assert v["groups"] == indexed[i ^ 1, j]["groups"]
                    assert (
                        v["ids"][: v["spans"][1][1]]
                        == indexed[i ^ 1, j]["ids"][: v["spans"][1][1]]
                    )
            for k in ["jpp", "prefix"]:
                # A better logit can tie in rank only at exact rounding equality for these raw probes.
                a = rr[0][k]
                b = rr[0][k + "rank"]
                assert (
                    np.sign(a[..., 0] - a[..., 1]) == np.sign(b[..., 1] - b[..., 0])
                ).all()
                assert b.shape == (752, meta["maps"], 2)
            for r in rr:
                a = r["mass"][first:]
                assert a.shape == (752 - first, len(meta["heads"]), 2)
                assert (
                    np.isfinite(a).all()
                    and np.all((a >= 0) & (a <= 1))
                    and a.sum(-1).max() <= 1.00001
                )
            train = pd.read_csv(TAB / f"{kind}-{group}-selected.csv")
            fixed = pd.read_csv(TAB / f"{kind}-main-selected.csv")
            assert train.equals(fixed)
            score = pd.read_csv(TAB / f"{kind}-{group}-scores.csv")
            summary_frame = pd.read_csv(TAB / f"{kind}-{group}-compare.csv")
            primary = summary_frame[summary_frame.metric == "single"].set_index(
                "method"
            )
            for method in [
                "BestRelative",
                "Question single",
                "Prefix",
                "JPP",
                "Trigram",
                "Raw single",
                "Prefix single",
            ]:
                u = [
                    z > 0 if data[i]["rev"] == 0 else z < 0
                    for i, z in enumerate(score[method], 224)
                ]
                assert abs(100 * np.mean(u) - primary.loc[method, "value"]) < 1e-5
            signed = rr[0]["mass"].astype(float)
            # Independent check of the reported selected relative-attention predictions.
            slots = [
                meta["heads"].index([row.layer, row.head]) for row in train.itertuples()
            ]
            u = signed[:, slots, :]
            X = (u[:, :, 0] - u[:, :, 1]) / u.sum(2).clip(1e-20)
            X = (X - X[:224].mean(0)) / X[:224].std(0).clip(1e-6)
            Y = np.array([1 - 2 * p["rev"] for p in data[:224]])
            w = np.linalg.lstsq(
                np.vstack([X[:224], np.sqrt(224) * np.eye(len(slots))]),
                np.r_[Y, np.zeros(len(slots))],
                rcond=None,
            )[0]
            assert np.allclose(score["BestRelative"], X[224:] @ w, atol=1e-6)
            rows.append(
                dict(
                    model=kind,
                    group=group,
                    forward_rows=len(inputs),
                    heads=len(meta["heads"]),
                    features=len(meta["selected"]),
                    lowest_output_cosine=min(s["check"][first:].min() for s in rr),
                    min_pair_mass=min(s["mass"][first:].sum(-1).min() for s in rr),
                    event_accuracy=primary.loc["BestRelative", "value"],
                    checked="passed",
                )
            )
    trials = pd.read_csv(TAB / "olmo-edit-trials.csv")
    assert (
        len(trials) == 1056 * 9 and not trials.duplicated(["id", "arm", "query"]).any()
    )
    assert trials[trials.arm == "base"].change.abs().max() == 0
    for key, df in trials.groupby("arm"):
        z = (
            pd.read_csv(TAB / "olmo-intervention.csv")
            .query('arm==@key and test=="all_queries"')
            .iloc[0]
        )
        assert (df.eligible & df.switch).sum() == z.switches and abs(
            z.value - df.change.mean()
        ) < 1e-8
    pd.DataFrame(rows).to_csv(TAB / "checks.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    verify()
