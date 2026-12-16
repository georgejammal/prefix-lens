"""Reconstruct the exact development selection and donor lookup without a GPU."""

from compare import *


def check():
    meta, raw, _ = pack("olmo", "transfer")
    chosen = json.loads((HERE / "olmo-edits.json").read_text())

    def ordered(gap):
        return np.argsort(-np.abs(effect(gap[:28]).mean((0, 1, 2))), kind="stable")[
            :8
        ].tolist()

    weights = [r["mass"] for r in raw]
    answer = ordered(diff(weights[1]) - diff(weights[2]))
    city = np.mean([a[:224].sum(-1) for a in weights[1:]], (0, 1))
    matched = []
    rng = np.random.default_rng(21879)
    for k in answer:
        low = k // 32 * 32
        candidates = [h for h in range(low, low + 32) if h not in answer + matched]
        matched.append(int(rng.choice(candidates)))
    assert chosen == dict(
        answer=answer,
        one=answer[:1],
        city=np.argsort(-city)[:8].tolist(),
        matched=matched,
        earlier=ordered(diff(weights[0])),
        prefix=[meta["heads"].index(v) for v in meta["selected"][:8]],
    )
    bank = dict(
        mass=np.stack([v[224:] for v in weights]),
        score=np.stack([stage["answer"][224:, 0] for stage in raw]),
    )
    file = HERE / "olmo-targets.npz"
    if not file.exists():
        np.savez_compressed(file, **bank)
    with np.load(file) as frozen:
        for k, v in bank.items():
            assert np.array_equal(frozen[k], v)
    print("All six head sets and the OLMo donor bank verified.")


if __name__ == "__main__":
    check()
