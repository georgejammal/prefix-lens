from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORAGE = Path(__file__).resolve().parents[1] / "cache"
CAPTURE = STORAGE / "readout-ablation-v2"
RESULTS = ROOT / "results/readout-ablation-v2"
RUN = Path(__file__).resolve().parent
N = {"qwen": 63, "olmo": 31}
COUNT = {"qwen": 329, "olmo": 227}
REV = {
    "qwen": "1cda14dd71a3f47115850eb790f416f165da1cb5",
    "olmo": "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc",
}


def schedules(n):
    return {"full": list(range(n)), "seven": [k * ((n + 1) // 8) for k in range(1, 8)]}
