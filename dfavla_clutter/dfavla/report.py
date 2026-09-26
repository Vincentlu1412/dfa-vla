import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .core import read_json, write_json, file_hash


def collect(root):
    root = Path(root)
    run = read_json(root / "run.json")
    if run["status"] != "complete" or run["evidence_type"] != "real_policy_rollout":
        raise ValueError("Only complete real-policy runs can be plotted; errors and smoke runs are excluded")
    rows = [read_json(p) for p in sorted(root.glob("*/episode.json"))]
    if len(rows) != run["expected_episodes"]:
        raise ValueError("Missing episode records")
    keys = [(r["task_id"], r["seed"], r["episode"], r["level"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate episodes")
    for r in rows:
        if (r["status"] != "completed" or type(r["success"]) is not bool
                or r["evidence_type"] != "real_policy_rollout" or r["plan_hash"] != run["plan_hash"]):
            raise ValueError("Incomplete or inconsistent episode")
        folder = root / r["scene_id"]
        if file_hash(folder / "actions.npy") != r["actions_sha256"]:
            raise ValueError("Action log hash mismatch")
        for name, expected in r["frames"].items():
            if file_hash(folder / name) != expected:
                raise ValueError("Frame hash mismatch")
    return run, rows


def paired_arrays(a, b, levels):
    def index(rows):
        return {(r["task_id"], r["seed"], r["episode"], r["level"]): r for r in rows}
    ia, ib = index(a), index(b)
    if set(ia) != set(ib):
        raise ValueError("Models must have exactly matching task/seed/episode/level tuples")
    for key in ia:
        if ia[key]["layout8_hash"] != ib[key]["layout8_hash"]:
            raise ValueError("Unpaired clutter layouts")
    pairs = sorted(set(k[:3] for k in ia))
    if any(p + (d,) not in ia for p in pairs for d in levels):
        raise ValueError("Incomplete clutter levels")
    return pairs, np.array([[[idx[p + (d,)]["success"] for d in levels] for p in pairs] for idx in (ia, ib)], float)


def plot_runs(openvla, dfa, out):
    ra, a = collect(openvla)
    rb, b = collect(dfa)
    if ra["model"] != "openvla" or rb["model"] != "dfa" or ra["plan_hash"] != rb["plan_hash"]:
        raise ValueError("Wrong models or mismatched scene plans")
    levels = ra["config"]["levels"]
    pairs, values = paired_arrays(a, b, levels)
    tasks = sorted(set(p[0] for p in pairs))
    # Paired task-cluster bootstrap: preserves all levels/models within a sampled task.
    # CI is across this task set; it is not training-seed uncertainty.
    taskmeans = np.stack([values[:, [i for i, p in enumerate(pairs) if p[0] == t], :].mean(axis=1) for t in tasks], axis=1)
    means = taskmeans.mean(axis=1)
    ci = None
    if len(tasks) >= 2:
        rng = np.random.default_rng(2027)
        boot = taskmeans[:, rng.integers(0, len(tasks), (5000, len(tasks))), :].mean(axis=2)
        ci = np.percentile(boot, [2.5, 97.5], axis=1)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(4.8, 3.1), layout="constrained")
    rows = []
    for m, label, color in [(0, "OpenVLA", "#63748B"), (1, "DFA-VLA", "#147D92")]:
        ax.plot(levels, means[m] * 100, "o-", color=color, label=label, lw=1.6, ms=4)
        if ci is not None:
            ax.fill_between(levels, ci[0, m] * 100, ci[1, m] * 100, color=color, alpha=.14)
        for j, d in enumerate(levels):
            rows.append({"model": label, "distractors": d, "success_rate": means[m, j],
                         "ci_low": None if ci is None else ci[0, m, j],
                         "ci_high": None if ci is None else ci[1, m, j],
                         "absolute_drop_pp_from_clean": 100 * (means[m, 0] - means[m, j]),
                         "episodes": len(pairs)})
    ax.set(xlabel="Added distractors", ylabel="Success rate (%)", xticks=levels, ylim=(0, 100))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.18)
    ax.legend(frameon=False)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(out / f"success_vs_clutter.{ext}", dpi=600)
    plt.close(fig)
    with (out / "summary.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (out / "episodes.csv").open("w", newline="", encoding="utf8") as f:
        fields = ["model", "task_id", "seed", "episode", "level", "success", "steps", "scene_id"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(a + b)
    write_json(out / "statistics.json", {"plan_hash": ra["plan_hash"], "task_count": len(tasks),
               "interval": "95% paired task-cluster percentile bootstrap; 5000 resamples; seed 2027" if ci is not None else "none: one task pilot",
               "training_seed_uncertainty": "not estimated: one checkpoint per method",
               "summary": rows})


def comparison(openvla, dfa, scene_id, step, out):
    ra, a = collect(openvla)
    rb, b = collect(dfa)
    if ra["plan_hash"] != rb["plan_hash"]:
        raise ValueError("Unpaired runs")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.7), layout="constrained")
    for ax, root, rows, label in zip(axes, (openvla, dfa), (a, b), ("OpenVLA", "DFA-VLA")):
        row = next(r for r in rows if r["scene_id"] == scene_id)
        path = Path(root) / scene_id / f"step{step:04d}.png"
        if not path.exists():
            raise ValueError(f"No exact frame at step {step}: {path}; select a shared recorded step, no nearest-frame substitution")
        ax.imshow(plt.imread(path))
        ax.set_title(f'{label} | step {step} | final success: {row["success"]}', fontsize=9)
        ax.axis("off")
    fig.suptitle(scene_id, fontsize=9)
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=400)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def scene_sheet(plan_dir, out):
    from .experiment import verify_plan
    plan = verify_plan(plan_dir)
    first = plan["scenes"][:4]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3), layout="constrained")
    for ax, s in zip(axes, first):
        folder = Path(plan_dir) / s["path"]
        meta = read_json(folder / "scene.json")
        ax.imshow(plt.imread(folder / "initial.png"))
        ax.set_title(f'{meta["level"]} added distractors', fontsize=10)
        ax.axis("off")
    fig.suptitle("Native LIBERO renders | scene validation only; no policy evaluation", fontsize=11)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=240)
    plt.close(fig)
