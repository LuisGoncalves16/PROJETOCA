#!/bin/bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
    echo "Usage: $0 <repeats> <warmup_batches> <sbatch args ... script args ...>"
    echo "Example:"
    echo "  $0 3 10 --account=... --partition=normal-a100-40 --gres=gpu:a100:1 --cpus-per-task=4 script_SLURM.sh --mode baseline --dataset imagenet --model alexnet"
    exit 1
fi

repeats="$1"
warmup_batches="$2"
shift 2

echo "Submitting ${repeats} repeated runs with warmup_batches=${warmup_batches}"
for idx in $(seq 1 "${repeats}"); do
    sbatch --array="${idx}-${idx}" "$@" --warmup_batches "${warmup_batches}"
done
