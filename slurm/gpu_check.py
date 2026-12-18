"""Print GPU info and run a small BF16 matmul; exits non-zero if CUDA is unusable. Called at job start."""
import sys

import torch

if not torch.cuda.is_available():
    sys.exit("CUDA not available: check --gres and the PyTorch CUDA build (slurm/setup_env.sh).")
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"GPU {i}: {p.name}, {p.total_memory / 2**30:.0f} GiB, compute capability {p.major}.{p.minor}")
print("torch", torch.__version__, "| CUDA build", torch.version.cuda, "| arch list", torch.cuda.get_arch_list())
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize()
print("BF16 matmul ok:", float((x @ x).float().abs().mean()) > 0)
