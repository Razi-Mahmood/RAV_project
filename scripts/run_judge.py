"""Run the judge over a folder of studies and write one JSON result per study.

Each study in --data-dir is a set of files named by study ID:
    <id>.jpg / <id>.png       chest X-ray
    <id>-candidate.txt        candidate report from an RRG model   (suffix: --candidate-suffix)
    <id>.txt                  ground truth report (optional; stored with the result for comparison,
                              never shown to the judge)

Examples:
    # Mac, local debugging
    python scripts/run_judge.py --model qwen3vl-8b --data-dir data/raw/examples
    # Cluster (Slurm array): each task takes every Nth study
    python scripts/run_judge.py --model qwen3vl-32b --backend hf --data-dir $RAV_DATA/examples \\
        --shard-index $SLURM_ARRAY_TASK_ID --num-shards $SLURM_ARRAY_TASK_COUNT
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

from rav.evaluation.parse import extract_json, verified_findings
from rav.models.judge import DEFAULT_MAX_IMAGE_SIDE, load_judge
from rav.prompts import PROMPT_VARIANTS, build_messages

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def find_studies(data_dir: Path, candidate_suffix: str) -> list[dict]:
    """Studies that have both an image and a candidate report, sorted by ID."""
    studies = []
    for image in sorted(p for p in data_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
        candidate = data_dir / f"{image.stem}{candidate_suffix}"
        if not candidate.exists():
            print(f"skip {image.name}: no {candidate.name}", file=sys.stderr)
            continue
        gt = data_dir / f"{image.stem}.txt"
        studies.append({"id": image.stem, "image": image, "candidate": candidate,
                        "gt": gt if gt.exists() else None})
    return studies


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen3vl-32b", help="short name from configs/models.yaml, repo id, or path")
    ap.add_argument("--backend", default="auto", choices=["auto", "mlx", "hf"])
    ap.add_argument("--adapter", default=None, help="LoRA adapter of a fine-tuned RAV model")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--candidate-suffix", default="-candidate.txt")
    ap.add_argument("--rrg-model", default="unknown", help="which model wrote the candidate reports")
    ap.add_argument("--prompt-variant", default="simple", choices=PROMPT_VARIANTS)
    ap.add_argument("--out-dir", type=Path, default=Path("experiments/judge_runs"))
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-image-side", type=int, default=DEFAULT_MAX_IMAGE_SIDE, help="0 = full size")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="only the first N studies of this shard")
    ap.add_argument("--overwrite", action="store_true", help="rerun studies that already have a result")
    args = ap.parse_args()

    studies = find_studies(args.data_dir, args.candidate_suffix)[args.shard_index :: args.num_shards]
    if args.limit:
        studies = studies[: args.limit]
    run_name = f"{Path(args.model).name}_{args.prompt_variant}" + (f"_{Path(args.adapter).name}" if args.adapter else "")
    out_dir = args.out_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in studies if args.overwrite or not (out_dir / f"{s['id']}.json").exists()]
    print(f"shard {args.shard_index}/{args.num_shards}: {len(studies)} studies, {len(todo)} to run -> {out_dir}")
    if not todo:
        return

    judge = load_judge(args.model, backend=args.backend, adapter_path=args.adapter,
                       max_image_side=args.max_image_side or None)
    print(f"loaded {judge.model_path} on {judge.backend}")

    n_ok = n_failed = 0
    for i, s in enumerate(todo, 1):
        candidate = s["candidate"].read_text().strip()
        record = {
            "study_id": s["id"],
            "model": judge.model_path,
            "backend": judge.backend,
            "adapter": args.adapter,
            "prompt_variant": args.prompt_variant,
            "rrg_model": args.rrg_model,
            "max_image_side": judge.max_image_side,
            "image": str(s["image"]),
            "candidate_report": candidate,
            "gt_report": s["gt"].read_text().strip() if s["gt"] else None,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        try:
            out = judge.run(s["image"], build_messages(candidate, variant=args.prompt_variant),
                            max_tokens=args.max_tokens, temperature=args.temperature)
            record.update(raw_output=out.text, prompt_tokens=out.prompt_tokens,
                          generation_tokens=out.generation_tokens, seconds=round(out.seconds, 1),
                          hit_max_tokens=out.hit_max_tokens)
            judgement = extract_json(out.text)
            record.update(judgement=judgement, verified_findings=verified_findings(judgement), error=None)
            n_ok += 1
            status = f"{judgement.get('overall', {}).get('verdict')} in {out.seconds:.0f}s"
        except Exception as e:  # keep going; the record says what failed
            record.setdefault("raw_output", None)
            record.update(judgement=None, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
            n_failed += 1
            status = f"FAILED: {record['error']}"
        (out_dir / f"{s['id']}.json").write_text(json.dumps(record, indent=2))
        print(f"[{i}/{len(todo)}] {s['id']}: {status}", flush=True)

    print(f"done: {n_ok} ok, {n_failed} failed")
    if n_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
