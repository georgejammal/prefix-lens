"""Complete the Base comparison, shared controls and gate-approved grid in one allocation."""

import subprocess, sys
from pathlib import Path
import torch

if torch.cuda.mem_get_info()[0] < 13 * 2**30:
    raise SystemExit("insufficient spare GPU memory")
name = "Qwen/Qwen3-1.7B-Base"
tag = name.split("/")[-1]
for result, script, options in [
    ("E2", "h_short_score.py", [name]),
    ("router-quadratic", "h_router_quadratic.py", ["test"]),
    ("P5", "h_experts.py", [name, "--positions", "192"]),
    ("E1", "h_gated_grid.py", [name]),
]:
    f = Path("../results") / result / tag
    if script == "h_gated_grid.py":
        f = f / "extended"
    if not (f / "result.json").exists():
        subprocess.run([sys.executable, "scripts/" + script, *options], check=True)
