#!/bin/bash
# Run the judge over a folder of studies on one B300 per array task.
# Submit from the repo root. Partition and account come from slurm/env.sh:
#
#   source slurm/env.sh
#   sbatch -p "$RAV_PARTITION" -A "$RAV_ACCOUNT" -o "$RAV_OUT/logs/%x-%A_%a.out" \
#          --array=0-3 slurm/run_judge.sbatch \
#          --model qwen3vl-32b --data-dir "$RAV_DATA/examples" --rrg-model XrayGPT
#
# Each array task takes every Nth study (N = array size). Extra arguments go to scripts/run_judge.py.
# Finished studies are skipped on rerun, so resubmitting after a timeout continues where it stopped.
#
#SBATCH --job-name=rav-judge
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=08:00:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
rav_check_env
rav_activate

export HF_HUB_OFFLINE=1          # use only weights already downloaded to $HF_HOME
export TOKENIZERS_PARALLELISM=false

echo "job $SLURM_JOB_ID task ${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1} on $(hostname)"
python slurm/gpu_check.py

python scripts/run_judge.py \
  --backend hf \
  --out-dir "$RAV_OUT/judge_runs" \
  --shard-index "${SLURM_ARRAY_TASK_ID:-0}" \
  --num-shards "${SLURM_ARRAY_TASK_COUNT:-1}" \
  "$@"
