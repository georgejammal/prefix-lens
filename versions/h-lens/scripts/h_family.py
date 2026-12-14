"""Verify shared J++ baseline ranks and report the multiplicity-aware confirmatory comparisons."""

import argparse, json
from pathlib import Path
import pandas as pd
from h_bootstrap import summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--root", default="..")
    a = p.parse_args()
    root = Path(a.root)
    name = a.model.split("/")[-1]
    base = root / "results"
    e = pd.read_csv(base / "E1" / name / "held-out-ranks.csv.gz", keep_default_na=False)
    b = pd.read_csv(
        base / "bias" / name / "held-out-ranks.csv.gz", keep_default_na=False
    )
    idx = ["eval", "item", "intermediate", "layer"]
    j1 = e[e.lens == "Jpp"].set_index(idx)["rank"].sort_index()
    j2 = b[b.lens == "Jpp"].set_index(idx)["rank"].sort_index()
    if not j1.equals(j2):
        raise ValueError("J++ baseline ranks differ across primary and secondary tests")
    frame = pd.concat(
        [e[e.lens.isin(["H", "Jpp"])], b[b.lens == "Background_Jpp"]], ignore_index=True
    )
    table = summarize(frame, references=["Jpp"], confidence=0.975)
    dest = base / "E1" / name
    table.to_csv(dest / "family-adjusted.csv", index=False)
    project = summarize(frame, references=["Jpp"], confidence=1 - 0.05 / 4)
    project.to_csv(dest / "project-adjusted.csv", index=False)
    concise = table.query(
        'eval=="macro" and weighting=="item" and k==10 and reference=="Jpp"'
    )
    results = {
        r.lens: dict(
            gain_pp=r.value_pp,
            lower=r.ci_lo_pp,
            upper=r.ci_hi_pp,
            statistically_positive=bool(r.ci_lo_pp > 0),
            meaningful=bool(r.ci_lo_pp > 0 and r.value_pp >= 3),
        )
        for r in concise.itertuples()
    }
    (dest / "family-result.json").write_text(
        json.dumps(
            dict(
                model=a.model,
                confidence=0.975,
                n_items=int(concise.n_items.iloc[0]),
                comparisons=results,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
