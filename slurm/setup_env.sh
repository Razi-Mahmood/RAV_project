#!/bin/bash
# Create the cluster Python environment. Run once on a login node, from the repo root:
#     bash slurm/setup_env.sh
set -euo pipefail
source slurm/env.sh
rav_check_env
if [[ -n "$RAV_MODULES" ]]; then module load $RAV_MODULES; fi
source "$(conda info --base)/etc/profile.d/conda.sh"

# PyTorch CUDA build. B300 (Blackwell Ultra) needs a recent build; check https://pytorch.org/get-started
# for the current CUDA wheel tags and change this if needed.
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"

conda create -y -n "$RAV_CONDA_ENV" python=3.12
conda activate "$RAV_CONDA_ENV"
pip install --upgrade pip
pip install torch torchvision --index-url "$TORCH_INDEX"
pip install -e ".[dev,cuda]"

mkdir -p "$RAV_DATA" "$RAV_OUT/logs" "$HF_HOME"
python -c "import torch, transformers; print('torch', torch.__version__, 'CUDA build', torch.version.cuda, '| transformers', transformers.__version__)"
echo "Done. Login nodes usually have no GPU: the GPU check runs at the start of each job (slurm/gpu_check.py)."
