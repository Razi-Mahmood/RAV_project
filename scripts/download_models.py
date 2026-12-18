"""Download the models in configs/models.yaml into the Hugging Face cache ($HF_HOME).

Run on a cluster login node (or any node with internet access), with HF_HOME pointing at shared
storage. Jobs then load the same repo ids offline (HF_HUB_OFFLINE=1).

    python scripts/download_models.py --list
    python scripts/download_models.py --group judges retrieval
    python scripts/download_models.py --name qwen3vl-32b rad-dino
    python scripts/download_models.py --all --mlx      # MLX 4-bit copies instead (Mac only)
"""
from __future__ import annotations

import argparse
import os
import sys

from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

from rav.models.registry import load_registry


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pick = ap.add_mutually_exclusive_group(required=True)
    pick.add_argument("--list", action="store_true", help="show the models and exit")
    pick.add_argument("--all", action="store_true")
    pick.add_argument("--group", nargs="+", help="groups from models.yaml: judges, retrieval, rrg")
    pick.add_argument("--name", nargs="+", help="short names from models.yaml")
    ap.add_argument("--mlx", action="store_true", help="download mlx_repo (Mac) instead of repo (cluster)")
    args = ap.parse_args()

    registry = load_registry()
    key = "mlx_repo" if args.mlx else "repo"

    if args.list:
        for group, models in registry.items():
            print(f"{group}:")
            for name, e in models.items():
                flags = " [gated]" if e.get("gated") else ""
                print(f"  {name:<14} {e.get(key) or '(none)'}{flags}")
        return

    if args.all:
        wanted = [(g, n) for g, models in registry.items() for n in models]
    elif args.group:
        unknown = set(args.group) - set(registry)
        if unknown:
            sys.exit(f"Unknown group(s) {sorted(unknown)}; choose from {sorted(registry)}.")
        wanted = [(g, n) for g in args.group for n in registry[g]]
    else:
        names = {n: g for g, models in registry.items() for n in models}
        unknown = set(args.name) - set(names)
        if unknown:
            sys.exit(f"Unknown model(s) {sorted(unknown)}; see --list.")
        wanted = [(names[n], n) for n in args.name]

    print(f"HF_HOME = {os.environ.get('HF_HOME', '(not set: ~/.cache/huggingface)')}")
    seen, failed = set(), []
    for group, name in wanted:
        repo = registry[group][name].get(key)
        if not repo:
            print(f"- {name}: no {key}, skipped ({registry[group][name].get('note', '')})")
            continue
        if repo in seen:
            continue
        seen.add(repo)
        print(f"- {name}: {repo} ...", flush=True)
        try:
            path = snapshot_download(repo)
            print(f"  ok -> {path}")
        except GatedRepoError:
            failed.append(name)
            print(f"  GATED: accept the license at https://huggingface.co/{repo} and run `hf auth login`.")
        except RepositoryNotFoundError:
            failed.append(name)
            print(f"  NOT FOUND (or no access): {repo}")
    if failed:
        sys.exit(f"Failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
