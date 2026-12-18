# Running RAV on the Slurm cluster (B300)

The Mac setup uses MLX with 4-bit weights. On the cluster the same code runs on PyTorch with Hugging Face `transformers` and the original BF16 weights. Prompts, parsing and outputs are shared between the two.

Run every command from the repo root on the cluster.

## One-time setup

1. **Clone the repo** to shared storage and fill in the `CHANGE_ME` values in `slurm/env.sh`: partition, account, and paths for data, outputs and the model cache.
2. **Create the Python environment** on a login node:
   ```bash
   bash slurm/setup_env.sh
   ```
   If your cluster loads conda or CUDA through `module load`, set `RAV_MODULES` in `env.sh` first. Check that `TORCH_INDEX` in `setup_env.sh` names a current PyTorch CUDA build.
3. **Download the models** on a login node, inside `tmux` or `screen`:
   ```bash
   bash slurm/download_models.sh --list                      # what's available
   bash slurm/download_models.sh --group judges retrieval    # ~130 GB
   ```
   MedGemma and MAIRA-2 are gated. Accept each license on huggingface.co, run `hf auth login`, then `bash slurm/download_models.sh --name medgemma-27b maira-2`. XrayGPT has no official Hugging Face repo, so copy its weights by hand.
4. **Copy the data** to `$RAV_DATA`. MIMIC-CXR must stay on storage approved under your PhysioNet data use agreement.

## Run the judge

Each study is a set of files named by ID in one folder: `<id>.jpg`, `<id>-candidate.txt` and, optionally, `<id>.txt` (the ground truth).

```bash
source slurm/env.sh
sbatch -p "$RAV_PARTITION" -A "$RAV_ACCOUNT" -o "$RAV_OUT/logs/%x-%A_%a.out" \
       --array=0-3 slurm/run_judge.sbatch \
       --model qwen3vl-32b --data-dir "$RAV_DATA/examples" --rrg-model XrayGPT
```

- `--array=0-3` splits the studies across 4 GPUs. Use `--array=0-0` for a single GPU.
- Results go to `$RAV_OUT/judge_runs/<model>_<prompt>/<id>.json`, one file per study.
- If a job times out, resubmit it: finished studies are skipped.
- Jobs run offline (`HF_HUB_OFFLINE=1`), so download models first.
- Each job starts with `slurm/gpu_check.py`, which prints the GPU and fails fast if the PyTorch build can't use it.

For a first test, add `--limit 1` and use `--array=0-0`.

## Judge models

| Name | Weights | Generic judge path |
|---|---|---|
| `qwen3vl-32b` | `Qwen/Qwen3-VL-32B-Instruct` | yes |
| `qwen3vl-8b` | `Qwen/Qwen3-VL-8B-Instruct` | yes |
| `nvreason-3b` | `nvidia/NV-Reason-CXR-3B` | yes |
| `chexagent-8b` | `StanfordAIMI/CheXagent-8b` | no: custom code, needs its own adapter |

All models are listed in `configs/models.yaml`.
