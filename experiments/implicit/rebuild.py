"""Build the tables. No model, GPUs, login or network required."""

import runpy
from pathlib import Path

if __name__ == "__main__":
    jobs = [
        "analysis",
        "paired",
        "contrast_report",
        "depth_control",
        "cross_report",
        "role_report",
        "audit",
        "comparisons",
        "country_report",
        "rank_support",
        "animal_report",
        "voice_report",
        "voice_stats",
        "flip_report",
        "link_roles",
        "text_control",
    ]
    for script in jobs:
        print("Processing", script, flush=True)
        runpy.run_path(
            str(Path(__file__).parent / (script + ".py")), run_name="__main__"
        )
