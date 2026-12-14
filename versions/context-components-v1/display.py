from routing_stats import root, read
from review import HERE
from pathlib import Path
import base64, json, numpy as np, sys


def make(dest):
    data = {}
    for name, c in read(root / "prompts.json")["prompts"].items():
        if not c["peer"]:
            continue
        stem = root / "traces" / (name + "-natural")
        if not stem.with_suffix(".json").exists():
            continue
        d = read(stem.with_suffix(".json"))
        with np.load(stem.with_suffix(".npz")) as z:
            a = z["attention"][:, :, -1, :]
            assert np.allclose(a.sum(-1), 1, atol=1e-5)
            att = base64.b64encode((a * 65535).round().astype("<u2").tobytes()).decode()
            data[name] = dict(
                to=c["peer"],
                city=c["cue"],
                tokens=c["tokens"],
                start=c["start"],
                stop=c["stop"],
                answer=c["answer"],
                gap=d["rows"]["clean"]["gap"],
                att=att,
                delta=z["effect"].ravel().tolist(),
                best=dict(
                    effect=int(z["effect"].argmax()),
                    cue=int(z["cue"].argmax()),
                    change=int(z["tv"].argmax()),
                ),
            )
    data = {k: v for k, v in data.items() if v["to"] in data}
    assert len(data) > 0
    template = (HERE / "attention-template.html").read_text()
    doc = template.replace(
        "REPLACE_DATA_HERE", json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    )
    assert len(doc.encode()) < 1000000
    dest.write_text(doc)
    print("checked", len(data), len(dest.read_bytes()))


if __name__ == "__main__":
    make(Path(sys.argv[1]))
