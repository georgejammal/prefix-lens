#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --requeue
# Submit from the repository root. Supply your own account, hardware and time via sbatch.
# Example allocations and prerequisites are documented in experiments/README.md.
set -euo pipefail
stage="${1:?Pass an experiment stage}"
model="${2:?Pass olmo, qwen or gemma}"
shift 2
case "$model" in olmo|qwen|gemma) ;; *) echo "Unknown model" >&2; exit 2;; esac

root="${STUDY_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export STUDY_WORK="${STUDY_WORK:-$root/runs/gpu/work}"
work="$STUDY_WORK"
if [[ ! -d "$work/implicit-v1/frozen" ]]; then
    echo "Prepare a run directory first with python experiments/replay.py prepare --out runs/gpu" >&2
    exit 2
fi
if [[ "$model" == gemma ]]; then
    : "${IP_GEMMA_READY:?Supply the local Gemma checkpoint manifest}"
fi
export PYTHONPATH="$work/jpp_lens/src:$work/implicit-v1/frozen:$work/implicit-v1${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
out="$work/../outputs"
ip="$work/implicit-v1"
ra="$work/role-attention-v1"
fa="$work/format-audit-v1"
python="${STUDY_PYTHON:-python3}"
cd "$work/jpp_lens"
case "$stage" in
    main|transfer|intervene|volta|voice|flip)
        export IP_OUT="$out/implicit-v1-volta" IP_VOLTA=1 ;;
    native|calibrate|format|poetry)
        export IP_OUT="$out/implicit-v1" CUBLAS_WORKSPACE_CONFIG=:4096:8
        unset IP_VOLTA ;;
    *) echo "Unrecognized stage $stage" >&2; exit 2 ;;
esac
case "$stage" in
    main|transfer)
        part="$stage"
        if [[ $stage == main ]]; then part=raw; fi
        export ROLE_OUT="$out/role-attention-v1/$part"
        args=("$ra/measure.py" "$model" --group "$stage") ;;
    intervene)
        [[ "$model" == olmo && -s "$ra/olmo-targets.npz" ]] || {
            echo "Prepare the OLMo donor file with check_interventions.py first." >&2
            exit 2
        }
        export ROLE_OUT="$out/role-attention-v1/edits"
        args=("$ra/causal.py") ;;
    native) args=("$ip/suite.py" "$model" "$@") ;;
    calibrate) [[ $model == gemma ]]; args=("$ip/calibrate.py" gemma) ;;
    volta) args=("$ip/volta.py" "$model" "$@") ;;
    voice|flip) args=("$ip/$stage.py" "$model" --volta) ;;
    format) args=("$fa/measure.py" "$model") ;;
    poetry) [[ $model == gemma ]]; args=("$fa/poetry_audit.py") ;;
esac
srun --ntasks=1 "$python" "${args[@]}"
