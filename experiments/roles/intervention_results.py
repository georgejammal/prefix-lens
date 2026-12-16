"""Compare each arm with its matched clean run. Keep the two roles distinct."""

from analyse import *
from compare import pack


def evaluate():
    ids = []
    pred = []
    arm = None
    for fname in sorted((OUT / "edits").glob("*.json")):
        f = json.loads(fname.read_text())
        if arm is None:
            arm = f["arms"]
        assert arm == f["arms"]
        for i, s in zip(f["ids"], f["scores"], strict=True):
            ids.append((f["stage"] - 1) * 528 + i - 224)
            pred.append(s)
    assert sorted(ids) == list(range(1056)), len(ids)
    ls = np.array(pred)[np.argsort(ids)].reshape(2, 528, len(arm), 2)
    meta, raw, rows = pack("olmo", "transfer")
    prior = np.stack([x["answer"][224:, 0, :] for x in raw[1:]])
    assert ls.shape == (2, 528, 9, 2) and np.isfinite(ls).all()
    assert np.allclose(prior, np.load(HERE / "olmo-targets.npz")["score"][1:])
    clean = arm.index("base")
    sham = arm.index("sham")
    print(
        "Previous clean disagreement",
        np.mean(ls[:, :, clean, :] != prior),
        np.max(abs(ls[:, :, clean, :] - prior)),
    )
    print(
        "Sham disagreement",
        np.mean(ls[:, :, sham, :] != ls[:, :, clean, :]),
        np.max(abs(ls[:, :, sham, :] - ls[:, :, clean, :])),
    )
    # Positive means preference for the recipient prompt's originally correct label.
    sym = np.where(np.arange(528) % 2 == 0, 1, -1)[None, :] * np.array([[1], [-1]])
    orig = (ls[:, :, :, 0] - ls[:, :, :, 1]) * sym[:, :, None]
    ok = orig[:, :, clean] > 0
    gap = orig[:, :, clean : clean + 1] - orig
    # For the larger denominator require only the original prompt correct.
    # For strict reciprocal pairs demand a correct baseline on both opposite verbs.
    coverage = ok.all(0)
    reciprocal = coverage & coverage[np.arange(528) ^ 3]
    all_results = []
    detail = []
    for i, name in enumerate(arm):
        delta = gap[:, :, i]
        switched = orig[:, :, i] < 0
        for q in range(2):
            for j in range(528):
                detail.append(
                    dict(
                        id=j + 224,
                        query=["source", "receiver"][q],
                        arm=name,
                        base_margin=orig[q, j, clean],
                        margin=orig[q, j, i],
                        change=delta[q, j],
                        eligible=ok[q, j],
                        switch=switched[q, j],
                        both=coverage[j],
                        reciprocal=reciprocal[j],
                    )
                )
        for field, mask, hit, v in [
            ("all_queries", ok, switched, delta),
            ("source", ok[0], switched[0], delta[0]),
            ("receiver", ok[1], switched[1], delta[1]),
            ("both", coverage, switched.all(0), delta.mean(0)),
            ("reciprocal", reciprocal, switched.all(0), delta.mean(0)),
        ]:
            effect = v.reshape(-1, 66, 8).mean((0, 2))
            yes = (hit & mask).reshape(-1, 66, 8).sum((0, 2))
            n = mask.reshape(-1, 66, 8).sum((0, 2))
            boot_total = n[draws].sum(1)
            boot_success = yes[draws].sum(1)
            if n.sum() > 0:
                low, high = np.percentile(
                    100 * boot_success[boot_total > 0] / boot_total[boot_total > 0],
                    [2.5, 97.5],
                )
                pct = 100 * yes.sum() / n.sum()
            else:
                low, high, pct = np.nan, np.nan, np.nan
            ref = gap[:, :, arm.index("matched")].reshape(2, 66, 8)
            cmp = effect - (
                ref.mean((0, 2))
                if field not in ["source", "receiver"]
                else ref[int(field == "receiver")].mean(-1)
            )
            cn = summary(cmp)
            all_results.append(
                dict(
                    arm=name,
                    test=field,
                    eligible=n.sum(),
                    groups=(n > 0).sum(),
                    switches=yes.sum(),
                    pct=pct,
                    pct_lo=low,
                    pct_hi=high,
                    **summary(effect),
                    gap_vs_matched=cn["value"],
                    vs_lo=cn["lo"],
                    vs_hi=cn["hi"],
                    p=perm(cmp),
                )
            )
    df = pd.DataFrame(all_results)
    df.to_csv(TAB / "olmo-intervention.csv", index=False)
    pd.DataFrame(detail).to_csv(TAB / "olmo-edit-trials.csv", index=False)
    print(
        df[df.test.isin(["all_queries", "both"])][
            [
                "arm",
                "test",
                "switches",
                "eligible",
                "pct",
                "value",
                "lo",
                "hi",
                "gap_vs_matched",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    evaluate()
