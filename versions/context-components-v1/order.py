"""Compare two clause orders. Choose wording solely by the clean inputs before any patch."""

from crossed import roster, mix, POLICIES
from common import save, digest
from paths import initialize, DIR, capture
from lens_evals.eval_utils import candidate_token_ids
from torch.nn import functional as F
import json, torch, time
import transfer

# Use the same cities and the same relations in every wording.
FORM = [
    ("Fact: {place} is in a country whose {task} is", "language", "capital"),
    (
        "Fact: The country where {place} is located has the following {task}:",
        "official language",
        "capital city",
    ),
    (
        "Fact: In the country where {place} is located, the {task} is",
        "language",
        "capital",
    ),
    (
        "Fact: In the country that contains {place}, the {task} is",
        "main language",
        "national capital",
    ),
    (
        "Question: What is the {task} of the country where {place} is located?\nAnswer:",
        "official language",
        "capital city",
    ),
    (
        "Fact: The {task} of the country where {place} is located is",
        "language",
        "capital",
    ),
    (
        "Fact: The {task} of the country where {place} is located is",
        "official language",
        "capital city",
    ),
    (
        "Fact: The {task} of the country containing {place} is",
        "main language",
        "national capital",
    ),
    (
        "Question: What country is {place} in, and what is its {task}?\nAnswer: The {task} is",
        "language",
        "capital",
    ),
    (
        "Question: In the country where {place} is located, what is the {task}?\nAnswer:",
        "official language",
        "capital city",
    ),
]


def compile_mask(T, city, task, dev):
    pos = torch.arange(T - 1)
    table = {k: torch.full_like(pos, i) for i, k in enumerate("BCT")}
    table["P"] = (
        torch.where(pos < min(task), 1, 2)
        if city < min(task)
        else torch.where(pos < city, 2, 1)
    )
    table["S"] = torch.zeros_like(pos)
    table["S"][task] = 2
    table["S"][city] = 1
    return torch.stack(
        [
            torch.stack([torch.full_like(pos, "BCTe".index(q)), table[k], table[v]])
            for q, k, v in POLICIES
        ]
    ).to(dev)


def prep(m, cities, fmt, mask):
    template, *words = fmt
    out = {}
    for place, (country, answers) in cities.items():
        for r, word in enumerate(words):
            prompt = template.format(place=place, task=word)
            ids = m.encode(prompt)
            tokens = [m.tokenizer.decode([int(i)]) for i in ids[0]]
            idx = tokens.index(" " + place)
            sols = candidate_token_ids(m.tokenizer, answers[r])
            assert sols and not set(sols) & set(ids[0].tolist())
            lp = m._lm_head(m.forward(ids).last_hidden_state[0, -1]).float()
            lp[mask] = -torch.inf
            grade = int(1 + (lp > lp[sols].max()).sum())
            out[place + str(r)] = dict(
                place=place,
                country=country,
                task=r,
                prompt=prompt,
                tokens=tokens,
                position=idx,
                answer=answers[r],
                forms=sols,
                rank=grade,
                word=m.tokenizer.decode([int(lp.argmax())]),
            )
    if len({len(c["tokens"]) for c in out.values()}) != 1:
        return
    for k, x in out.items():
        q = out[x["place"] + str(1 - x["task"])]
        ids = [j for j, (a, b) in enumerate(zip(x["tokens"], q["tokens"])) if a != b]
        x["relation"] = ids
        assert x["position"] not in ids and max(ids) < len(x["tokens"]) - 1
        x["order"] = "city_first" if x["position"] < min(ids) else "task_first"
    return out


def quality(cases):
    return (
        sum(
            c["rank"] == 1 and cases[c["place"] + "1"]["rank"] == 1
            for c in cases.values()
            if c["task"] == 0
        ),
        sum(c["rank"] == 1 for c in cases.values()),
    )


def evaluate(m, questions, mask, folder, sig):
    clock = time.monotonic()
    cities = roster()
    dest = folder / "crossed"
    vec = {}
    for key, c in questions.items():
        x = capture(m, m.encode(c["prompt"]))
        vec[key] = {k: x[k] for k in ["input", "k", "v", "q", "state", "prob", "mlp"]}
        del x
    save(
        dest / "cases.json",
        dict(
            questions=questions, signature=sig, policies=["".join(p) for p in POLICIES]
        ),
    )
    for name, z in questions.items():
        c = z["place"]
        r = z["task"]
        other_task = c + str(1 - r)
        idx = z["position"]
        path = dest / (name + ".json")
        if path.is_file():
            assert json.loads(path.read_text())["signature"] == sig
            continue
        results = []
        route = compile_mask(len(z["tokens"]), idx, z["relation"], m.input_device)
        for other, (group, _) in cities.items():
            if group == z["country"]:
                continue
            oc = other + str(r)
            target = other + str(1 - r)
            assert [
                j
                for j, (a, b) in enumerate(zip(z["tokens"], questions[oc]["tokens"]))
                if a != b
            ] == [idx]
            hs = mix(m, [vec[name], vec[oc], vec[other_task]], route)
            logits = m.unembed(hs).float()
            logits[:, mask] = -torch.inf
            grades = {}
            checks = []
            for role, key, control in [
                ("base", name, "eBB"),
                ("city", oc, "eCC"),
                ("task", other_task, "eTT"),
                ("new", target, None),
            ]:
                peak = logits[:, questions[key]["forms"]].amax(1)
                grades[role] = (1 + (logits > peak[:, None]).sum(1)).tolist()
                grades[role + "_logit"] = peak.tolist()
                if control is not None:
                    index = POLICIES.index(tuple(control))
                    checks.append(
                        float(
                            F.cosine_similarity(
                                hs[index].float(),
                                vec[key]["state"][-1, -1].float(),
                                dim=0,
                            )
                        )
                    )
            assert min(checks) > 0.96, checks
            results.append(
                dict(
                    source=name,
                    place_donor=oc,
                    task_donor=other_task,
                    target=target,
                    checks=checks,
                    word=m.tokenizer.batch_decode(logits.argmax(1)[:, None].tolist()),
                    **grades,
                )
            )
        save(path, dict(signature=sig, results=results))
        print("SAVED", name, round(time.monotonic() - clock, 2))
    # Keep the exact transfer implementation. The new output folder has a link to the two reference cases.
    transfer.DIR = folder
    transfer.controls(questions, vec, m, mask, sig)


@torch.no_grad()
def main():
    m = initialize()
    mask = json.loads((DIR / "prompts.json").read_text())["mask"]
    candidates = {}
    sig = digest("order.py", "crossed.py", "transfer.py", "circuit.py", "replay.py")
    for i, fmt in enumerate(FORM):
        qs = prep(m, roster(), fmt, mask)
        if not qs:
            continue
        print("CLEAN", i, quality(qs))
        candidates[str(i)] = qs
    chosen = {}
    for side in ["city_first", "task_first"]:
        picked = max(
            (k for k, v in candidates.items() if v["Milan0"]["order"] == side),
            key=lambda k: quality(candidates[k]),
        )
        chosen[side] = picked
    save(
        DIR / "wording.json", dict(choices=chosen, signature=sig, candidates=candidates)
    )
    print("FROZEN", chosen)
    for name, k in chosen.items():
        folder = DIR / name
        folder.mkdir(exist_ok=True, parents=True)
        # Copy the two reference head arrays for a self-contained set of results.
        import shutil

        (folder / "traces").mkdir(exist_ok=True)
        for ref in ["cairo-natural.npz", "moscow-natural.npz"]:
            shutil.copyfile(DIR / "traces" / ref, folder / "traces" / ref)
        evaluate(m, candidates[k], mask, folder, sig)
    print("COMPLETE", torch.cuda.max_memory_allocated() / 1e9)


if __name__ == "__main__":
    main()
