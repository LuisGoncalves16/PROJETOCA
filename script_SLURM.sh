#!/bin/bash
#SBATCH --job-name=dataloader-baseline
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --account=f202500010hpcvlabuminhox
#SBATCH --partition=normal-x86
#SBATCH --output=baseline.out
#SBATCH --error=baseline.err

set -euo pipefail

source /share/env/module_select.sh
module purge
module load Python/3.12.3-GCCcore-13.3.0

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
ENV_DIR="${PROJECT_DIR}/env"
DATA_DIR="${PROJECT_DIR}/data"

cd "${PROJECT_DIR}"

if [ ! -f "${ENV_DIR}/bin/activate" ]; then
    echo "Virtual environment not found at ${ENV_DIR}"
    echo "Run ./setup_deucalion.sh on the login node first."
    exit 1
fi

source "${ENV_DIR}/bin/activate"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

if [ "${1:-}" = "--smoke-test" ]; then
    shift
    python test_dl.py "$@"
else
    has_num_workers_arg=0
    has_repeat_index_arg=0
    for arg in "$@"; do
        if [ "${arg}" = "--num_workers" ]; then
            has_num_workers_arg=1
        fi
        if [ "${arg}" = "--repeat_index" ]; then
            has_repeat_index_arg=1
        fi
    done

    extra_args=()
    if [ "${has_repeat_index_arg}" -eq 0 ] && [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
        extra_args+=(--repeat_index "${SLURM_ARRAY_TASK_ID}")
    fi

    if [ "${has_num_workers_arg}" -eq 1 ]; then
        python -u run_baseline.py \
            --data_dir "${DATA_DIR}" \
            "${extra_args[@]}" \
            "$@"
    else
        python -u run_baseline.py \
            --num_workers "${SLURM_CPUS_PER_TASK}" \
            --data_dir "${DATA_DIR}" \
            "${extra_args[@]}" \
            "$@"
    fi
fi
