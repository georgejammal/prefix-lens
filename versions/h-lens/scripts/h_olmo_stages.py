import subprocess, sys

for args in (
    ["scripts/h_pipeline.py", "allenai/Olmo-3-7B-Instruct", "grade", "tuned"],
    ["scripts/h_released.py", "--tuned"],
):
    subprocess.run([sys.executable, *args], check=True)
