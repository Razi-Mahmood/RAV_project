"""Look up models listed in configs/models.yaml."""
from __future__ import annotations

from pathlib import Path

import yaml

MODELS_YAML = Path(__file__).resolve().parents[3] / "configs" / "models.yaml"


def load_registry(path: str | Path = MODELS_YAML) -> dict[str, dict[str, dict]]:
    """Return {group: {name: entry}} from models.yaml."""
    with open(path) as f:
        return yaml.safe_load(f)


def find_model(name: str, path: str | Path = MODELS_YAML) -> dict | None:
    """Return the entry for a short name like "qwen3vl-32b", or None if it isn't listed."""
    for group in load_registry(path).values():
        if name in group:
            return group[name]
    return None


def resolve_model_path(name_or_path: str, backend: str) -> str:
    """Map a short name from models.yaml to the repo for this backend; pass anything else through.

    backend "mlx" uses mlx_repo, backend "hf" uses repo.
    """
    entry = find_model(name_or_path)
    if entry is None:
        return name_or_path  # already a repo id or a local path
    key = "mlx_repo" if backend == "mlx" else "repo"
    if not entry.get(key):
        raise ValueError(f"{name_or_path!r} has no {key} in models.yaml, so it can't run on the {backend} backend.")
    return entry[key]
