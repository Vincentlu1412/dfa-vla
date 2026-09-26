"""Run the preregistered rho or LIBERO-Goal K sensitivity series serially."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["rho", "goal-k"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--mobile-sam-checkpoint", type=Path, required=True)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def commands(args: argparse.Namespace) -> list[list[str]]:
    fixed = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "train_sparse_openvla.py"),
        "--variant", "dfa",
        "--checkpoint", args.checkpoint,
        "--revision", args.revision,
        "--data-root", str(args.data_root),
        "--dataset-name", args.dataset_name,
        "--mobile-sam-checkpoint", str(args.mobile_sam_checkpoint),
        "--proposal-cache", str(args.proposal_cache),
        "--max-steps", str(args.max_steps),
        "--seed", str(args.seed),
    ]
    result = []
    if args.kind == "rho":
        for rho in (0.5, 0.7, 0.8, 0.9, 0.95):
            result.append(
                fixed + ["--rho", str(rho), "--top-k", "5", "--out", str(args.out_root / f"rho-{rho:g}")]
            )
    else:
        if args.dataset_name != "libero_goal_no_noops":
            raise ValueError("goal-k sweep requires --dataset-name libero_goal_no_noops")
        for k in ("2", "5", "10", "20", "all"):
            result.append(
                fixed + ["--rho", "0.9", "--top-k", k, "--out", str(args.out_root / f"k-{k}")]
            )
    return result


def main() -> None:
    args = parse_args()
    if args.out_root.exists() and any(args.out_root.iterdir()):
        raise FileExistsError(f"Refusing to mix runs in nonempty {args.out_root}")
    args.out_root.mkdir(parents=True, exist_ok=True)
    for command in commands(args):
        print(subprocess.list2cmdline(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True, cwd=PROJECT_ROOT)


if __name__ == "__main__":
    main()
