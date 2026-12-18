#!/bin/bash
# Download model weights into $HF_HOME. Run on a login node (compute nodes are often offline),
# from the repo root. Arguments go to scripts/download_models.py, for example:
#     bash slurm/download_models.sh --list
#     bash slurm/download_models.sh --group judges retrieval
#     bash slurm/download_models.sh --name medgemma-27b maira-2    # gated: run `hf auth login` first
# Large downloads can take a while; run inside tmux/screen so a dropped connection doesn't stop them.
set -euo pipefail
source slurm/env.sh
rav_check_env
rav_activate
python scripts/download_models.py "$@"
