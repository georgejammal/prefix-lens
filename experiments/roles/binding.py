"""Composition test. The two candidate names are alphabetized, with no true alignment
provided to the readout. Learn to associate countries with city positions separately
from predicting the event role. The only inputs are country logits and city attentions.
"""

from compare import *


def antisymmetric(train, score, y):
    # Augment every training example with swapped candidate columns and inverted output.
    # Analytic equivalent of ridge() on that symmetric set, with an exact zero mean.
    scale = np.mean(train**2, axis=0) ** 0.5
    scale = scale.clip(min=1e-6)
    z = train / scale
    w = np.linalg.solve(z.T @ z + len(train) * np.eye(train.shape[1]), z.T @ y)
    return (score / scale) @ w


def experiment(model, group):
    meta, raw, events = pack(model, group)
    data = raw[0]
    # Construct the view that a real two-option evaluation could supply. Country X
    # precedes Y alphabetically. The sign of alignment is held back for supervision.
    ix = np.argsort([ev["names"] for ev in events], axis=1)
    align = np.where(ix[:, 0] == 0, 1.0, -1.0)
    role = np.array([1.0 - 2 * ev["rev"] for ev in events])
    truth = align * role
    n = 224
    A = data["mass"].astype(float)
    rel = diff(A / A.sum(-1, keepdims=True).clip(1e-20))
    h = np.argsort(-np.abs(effect(rel[:dev]).mean((0, 1, 2))), kind="stable")[
        : meta["maps"]
    ]
    who = ridge(rel[..., h]).reshape(-1)
    fixed = [meta["heads"].index(c) for c in meta["selected"]]
    original = ridge(rel[..., fixed]).reshape(-1)
    q = diff(raw[1]["mass"]) - diff(raw[2]["mass"])
    col, orientation = choose(q)
    asked = q[..., col].reshape(-1) * orientation
    assert np.allclose(
        who[n:], pd.read_csv(TAB / f"{model}-{group}-scores.csv").BestRelative
    )
    surface = ridge(lexical(events)).reshape(-1)
    feat = {}
    invariant = {}
    for lens in ["jpp", "prefix", "avg", "duplicate"]:
        v = np.take_along_axis(data[lens].astype(float), ix[:, None, :], axis=-1)
        feat[lens] = v[:, :, 0] - v[:, :, 1]
        invariant[lens] = np.column_stack([v.mean(-1), np.abs(feat[lens])])
    feat["combined"] = np.column_stack([feat["jpp"], feat["prefix"]])
    invariant["combined"] = np.column_stack([invariant["jpp"], invariant["prefix"]])
    outcomes = []
    traces = []
    for key, x in feat.items():
        where = antisymmetric(x[:n], x[n:], align[:n])
        direct = antisymmetric(x[:n], x[n:], truth[:n])
        joint = where * who[n:]
        post = where * asked[n:]
        # Same two labels and same two-step decision. Use only the unordered country scores
        # to estimate roles. The absolute gap and mean retain both scores per vocabulary list.
        logits_only = where * ridge(by_pair(invariant[key])).reshape(-1)[n:]
        text_only = where * surface[n:]
        # Randomize which event owns the role score, within country pair, city order,
        # and either voice (A) or grammatical subject (B). Average the two possible assignments.
        partner = np.arange(len(where)) ^ (1 if group == "main" else 3)
        wrong = where * who[n:][partner]
        x2 = -x[n:]
        assert np.allclose(-where, antisymmetric(x[:n], x2, align[:n]))
        tr = pd.DataFrame(
            dict(
                model=model,
                group=group,
                lens=key,
                id=np.arange(224, 752),
                country_x=[sorted(r["names"])[0] for r in events[n:]],
                country_y=[sorted(r["names"])[1] for r in events[n:]],
                answer_sign=truth[n:],
                alignment_sign=align[n:],
                source_sign=role[n:],
                direct=direct,
                order=where,
                source=who[n:],
                joint=joint,
                asked=post,
                logits_only=logits_only,
                text_only=text_only,
                partner_role=wrong,
            )
        )
        traces.append(tr)
        methods = {
            "two stage logits": (logits_only * truth[n:] > 0),
            "joint text": (text_only * truth[n:] > 0),
            "partner role": (wrong * truth[n:] > 0),
            "alignment": (where * align[n:] > 0),
            "direct": (direct * truth[n:] > 0),
            "joint": (joint * truth[n:] > 0),
            "role with known alignment": (who[n:] * role[n:] > 0),
            "joint frozen Prefix heads": (where * original[n:] * truth[n:] > 0),
            "joint after questions": (post * truth[n:] > 0),
            "both steps right": (where * align[n:] > 0) & (who[n:] * role[n:] > 0),
        }
        measures = {
            k: 100 * v.astype(float).reshape(66, 8).mean(1) for k, v in methods.items()
        }
        for key2 in [
            "two stage logits",
            "joint text",
            "partner role",
            "joint",
            "direct",
            "joint frozen Prefix heads",
            "role with known alignment",
            "joint after questions",
        ]:
            ok = methods[key2].reshape(66, 2, 2, 2)
            # Change actor at fixed voice for main, or verb at fixed subject for transfer.
            if group == "transfer":
                ok = np.stack([ok[:, :, 0, :], ok[:, :, 1, ::-1]], axis=-1)
            measures[key2 + " strict"] = 100 * ok.all(-1).mean((1, 2))
        for suffix in ["", " strict"]:
            measures["permuted" + suffix] = (
                measures["joint" + suffix] + measures["partner role" + suffix]
            ) / 2
        for a, b in [
            ("joint", "two stage logits"),
            ("joint strict", "two stage logits strict"),
            ("joint", "direct"),
            ("joint strict", "direct strict"),
            ("joint", "joint frozen Prefix heads"),
        ]:
            measures[a + " minus " + b] = measures[a] - measures[b]
        for method, z in measures.items():
            outcomes.append(
                dict(model=model, group=group, lens=key, condition=method, **summary(z))
            )
    return outcomes, pd.concat(traces)


if __name__ == "__main__":
    import sys

    if not sys.argv[1:]:
        work = [(k, g) for k in names for g in ["main", "transfer"]]
    else:
        work = [(k, "main") for k in names] + [("olmo", "transfer")]
    z = [experiment(k, g) for k, g in work]
    frame = pd.DataFrame([item for items, _ in z for item in items])
    if not sys.argv[1:]:
        frame.to_csv(TAB / "binding.csv", index=False)
        pd.concat([c for _, c in z]).to_csv(
            TAB / "binding-predictions.csv", index=False
        )
    print(
        frame[frame.lens.isin(["prefix", "jpp"])]
        .pivot(index=["lens", "condition"], columns=["model", "group"], values="value")
        .round(1)
        .to_string()
    )
