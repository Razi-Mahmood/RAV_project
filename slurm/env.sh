# Cluster settings shared by every script in slurm/. Fill in the CHANGE_ME values once.
# Sourced by the job scripts; submit jobs from the repo root so this path resolves.

# Slurm
export RAV_PARTITION="CHANGE_ME"          # GPU partition with the B300 nodes
export RAV_ACCOUNT="CHANGE_ME"            # Slurm account / allocation to charge

# Shared storage (visible from login and compute nodes)
export RAV_ROOT="CHANGE_ME/RAV_project"   # this repo, cloned on the cluster
export RAV_DATA="CHANGE_ME/rav_data"      # datasets; must be storage approved for MIMIC-CXR under your PhysioNet DUA
export RAV_OUT="CHANGE_ME/rav_outputs"    # judge results, checkpoints, logs
export HF_HOME="CHANGE_ME/hf_cache"       # Hugging Face model cache (~200 GB for all models)

# Python environment (created by slurm/setup_env.sh)
export RAV_CONDA_ENV="rav"

# Optional: modules your cluster needs loaded before conda/CUDA, e.g. "anaconda3 cuda/13.0".
# Leave empty if PyTorch's bundled CUDA libraries are enough (the usual case with pip wheels).
export RAV_MODULES=""

# Fail early if a setting was not filled in.
rav_check_env() {
  local v
  for v in RAV_PARTITION RAV_ACCOUNT RAV_ROOT RAV_DATA RAV_OUT HF_HOME; do
    if [[ "${!v}" == *CHANGE_ME* ]]; then
      echo "slurm/env.sh: set $v (still '${!v}')" >&2
      return 1
    fi
  done
}

# Load modules and activate the conda env.
rav_activate() {
  if [[ -n "$RAV_MODULES" ]]; then module load $RAV_MODULES; fi
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$RAV_CONDA_ENV"
}
