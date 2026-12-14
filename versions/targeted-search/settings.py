from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORAGE = Path(__file__).resolve().parents[1] / "cache"
CAPTURE = STORAGE / "targeted-readout-v1"
RESULTS = ROOT / "results/targeted-readout-v1"
RUN = Path(__file__).resolve().parent
N = {"qwen": 63, "olmo": 31}
COUNT = {"qwen": 329, "olmo": 227}
REV = {
    "qwen": "1cda14dd71a3f47115850eb790f416f165da1cb5",
    "olmo": "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc",
}


def schedules(n):
    return {
        "spread": [(i * (n - 1) + 2) // 4 for i in range(5)],
        "deep": list(range(n - 5, n)),
    }
