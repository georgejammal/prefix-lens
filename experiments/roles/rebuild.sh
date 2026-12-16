#!/bin/bash
# CPU-only replay from the included attention masses and candidate scores.
set -euo pipefail
cd "$(dirname "$0")/../.."
W=work/role-attention-v1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 "$W/archives.py"
for name in analyse controls maps; do python3 "$W/$name.py" olmo qwen gemma; done
for group in main transfer;do
 python3 "$W/compare.py" "$group" olmo qwen gemma
 python3 "$W/depth.py" "$group" olmo qwen gemma
done
python3 "$W/check_interventions.py"
python3 "$W/intervention_results.py"
python3 "$W/case.py"
python3 "$W/case.py" summary
python3 "$W/robustness.py"
python3 "$W/binding.py"
python3 "$W/check_binding.py"
python3 "$W/binding_fig.py"
python3 "$W/figures.py"
python3 "$W/reversal_points.py"
python3 "$W/depth.py" plot
python3 "$W/audit.py"
python3 "$W/verify.py"
python3 "$W/report.py"
