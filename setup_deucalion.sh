#!/bin/bash

set -euo pipefail

source /share/env/module_select.sh
module purge
module load Python/3.12.3-GCCcore-13.3.0

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="${PROJECT_DIR}/env"
DATA_DIR="${PROJECT_DIR}/data"

cd "${PROJECT_DIR}"

python3 -m venv "${ENV_DIR}"
source "${ENV_DIR}/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
mkdir -p "${DATA_DIR}"

python - <<'PY'
from torchvision import datasets

datasets.CIFAR10(root="data", train=True, download=True)
PY

echo "Environment created at ${ENV_DIR}"
echo "Dataset available at ${DATA_DIR}"
