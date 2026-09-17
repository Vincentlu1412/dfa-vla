#!/usr/bin/env python
"""LIBERO-Clutter suite generator.

Evaluating robustness to clutter needs no retraining: existing checkpoints are
scored under increasing distractor counts, so the suite is cheap to run once
generated.

The suite must be released publicly (code + task definitions + seeds), otherwise
it is an unreproducible benchmark that you alone can score on, and reviewers
will discount it accordingly.

Protocol to pre-register (fill in, then do not change)
------------------------------------------------------
  distractor counts n : {0, 3, 5, 8}
  asset pool          : LIBERO objects NOT referenced by the task's BDDL goal,
                        and not visually confusable with the target by class
                        name (record the exclusion list explicitly)
  placement           : rejection-sample poses on the table surface until
                        (a) no mesh interpenetration, (b) no occlusion of the
                        target's centroid from the agentview camera, (c) outside
                        a radius r of the target so the task stays solvable
  seeds               : one placement seed per (task, n, episode) triple, logged
  solvability check   : replay the ground-truth demo in the cluttered scene;
                        drop any scene where the demo itself fails
                        <-- do not skip this; without it a "robustness drop" may
                            just be scenes that became impossible

Reported quantity is DEGRADATION, not raw SR:
    delta(n) = SR(n=0) - SR(n)
Comparing raw SR across methods at n=8 confounds robustness with base skill.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# ---------------------------------------------------------------------------
# TODO(you): pin your LIBERO version before writing this. The BDDL scene/task
# API differs between the original release and later forks, and the object
# registry name ("libero_object" vs per-suite pools) moved. Everything below is
# the intended structure; the three functions marked NotImplementedError are the
# parts that must be written against the LIBERO version you actually install.
# ---------------------------------------------------------------------------


def load_task_bddl(suite: str, task_id: int):
    """Return the parsed BDDL for one LIBERO task."""
    raise NotImplementedError("Bind to your installed LIBERO's BDDL loader.")


def goal_referenced_objects(bddl) -> set[str]:
    """Objects named in the goal predicate -- these can never be distractors.

    This same mapping gives you the target-object label that losses.align_infonce
    needs, so writing it well pays for itself twice.
    """
    raise NotImplementedError


def sample_distractor_poses(bddl, n: int, pool: list[str], rng_seed: int):
    """Rejection-sample n distractor (object, pose) pairs. See docstring rules."""
    raise NotImplementedError


def build_suite(suite: str, counts: list[int], out_dir: Path,
                episodes_per_task: int, seed0: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []

    task_ids = range(10)  # LIBERO-Spatial has 10 tasks
    for task_id in task_ids:
        bddl = load_task_bddl(suite, task_id)
        protected = goal_referenced_objects(bddl)

        for n in counts:
            for ep in range(episodes_per_task):
                seed = seed0 + 1000 * task_id + 100 * n + ep
                if n == 0:
                    placement = []
                else:
                    pool = [o for o in DISTRACTOR_POOL if o not in protected]
                    placement = sample_distractor_poses(bddl, n, pool, seed)

                manifest.append({
                    "suite": suite,
                    "task_id": task_id,
                    "n_distractors": n,
                    "episode": ep,
                    "seed": seed,
                    "distractors": placement,
                    "demo_replay_ok": None,   # filled by verify_solvable()
                })

    path = out_dir / f"{suite}_clutter_manifest.json"
    path.write_text(json.dumps(manifest, indent=2))
    print(f"wrote {len(manifest)} scenes -> {path}")
    print("NEXT: run verify_solvable() before using any of these for evaluation.")


DISTRACTOR_POOL: list[str] = [
    # TODO(you): fill from your LIBERO asset registry, then freeze this list and
    # paste it into the paper's appendix verbatim.
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--counts", type=int, nargs="+", default=[0, 3, 5, 8])
    ap.add_argument("--episodes-per-task", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/libero_clutter"))
    args = ap.parse_args()

    build_suite(args.suite, args.counts, args.out,
                args.episodes_per_task, args.seed0)


if __name__ == "__main__":
    main()
