"""What can a shallow model learn from the same wording and boundaries?"""

import numpy as np
from roles import text_gram, centered, report, fit_predict
from analysis import read, save_csv, S
from make_sentence import NOUNS, VERBS


def fit(K, train, labels):
    g = centered(K, train)
    gram = (g + g * g) * 0.5
    return gram[:, train] @ np.linalg.solve(
        gram[np.ix_(train, train)] + np.eye(len(train)) * 0.03, labels
    )


def run():
    rows = read(S / "sentences.json") + read(S / "transfer.json")
    train = np.array([i for i, r in enumerate(rows) if r["split"] == "train"])
    test = [i for i, r in enumerate(rows) if r["split"] != "train"]
    nouns = list(NOUNS)
    verbs = list(VERBS)
    idx = np.array([int(rows[i]["id"][-1]) for i in train])
    Y = np.array([rows[i]["roles"] for i in train])
    X = np.array([v[::2][:: (-1 if k else 1)] for v, k in zip(Y, idx)])
    # Each prefix ends as the corresponding clue finishes.
    parts = [r["prompt"].split(". ") for r in rows]
    out = []
    for n in [1, 2, 3]:
        K = text_gram(rows, n)
        _, _, pred = fit_predict(K, rows, 2)
        raw = report(pred, rows)
        out.extend(dict(reader="direct", ngram=n, split=s, **v) for s, v in raw.items())
        partscores = []
        for j in (0, 1):
            clips = [dict(prompt=". ".join(t[: j - 2]) + ".") for t in parts]
            L = text_gram(clips, n)
            partscores.append(fit(L, train, np.equal.outer(X[:, j], nouns)))
        action = fit(
            K, train, np.column_stack((idx * 2 - 1, np.equal.outer(Y[:, 1], verbs)))
        )
        pred = []
        for i in test:
            T = partscores[0][i, :, None] + partscores[1][i, None, :]
            np.fill_diagonal(T, -np.inf)
            a, b = np.unravel_index(T.argmax(), T.shape)
            if action[i, 0] > 0:
                a, b = b, a
            pred.append(
                dict(
                    id=rows[i]["id"],
                    words=[nouns[a], verbs[action[i, 1:].argmax()], nouns[b]],
                )
            )
        raw = report(pred, rows)
        out.extend(dict(reader="factor", ngram=n, split=s, **v) for s, v in raw.items())
    save_csv("word_controls", out)
    print(
        [
            (v["reader"], v["split"], v["sentence"], v["both"])
            for v in out
            if v["ngram"] == 3
        ]
    )


if __name__ == "__main__":
    run()
