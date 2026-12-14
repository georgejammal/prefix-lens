"""Run the already locked, low-memory held-out scoring stages within one allocated GPU."""

import argparse
import subprocess
import sys
import torch

p = argparse.ArgumentParser()
p.add_argument("model")
a = p.parse_args()
free, total = torch.cuda.mem_get_info()
if free < 14 * 2**30:
    raise SystemExit(
        "insufficient free GPU memory to share with active derivative measurement"
    )
print("Free GPU GiB before scoring", free / 2**30, flush=True)
flags = ["--secondary"] if a.model.endswith("1.7B") else []
for script, opts in [("h_confirm.py", flags), ("h_response.py", [])]:
    subprocess.run([sys.executable, "scripts/" + script, a.model, *opts], check=True)
