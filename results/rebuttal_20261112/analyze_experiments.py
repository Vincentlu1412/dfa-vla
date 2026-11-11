"""Audit the downloaded DFA-VLA evidence and render simulation figures."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
EVAL = EVIDENCE / "rebuttal-eval"
FIGURES = ROOT / "figures"
VARIANTS = ("dense", "sparse_global", "dfa")
LABELS = {"dense": "Dense", "sparse_global": "Sparse-global", "dfa": "DFA-VLA"}
COLORS = {"dense": "#0072B2", "sparse_global": "#D55E00", "dfa": "#009E73"}
MARKERS = {"dense": "o", "sparse_global": "s", "dfa": "^"}
LEVELS = (0, 3, 5, 8)


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    serialized = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_file(path, expected):
    require(path.is_file(), f"Missing file {path}")
    require(sha256(path) == expected, f"Hash mismatch {path}")


def save_figure(figure, stem):
    for extension in ("png", "pdf"):
        figure.savefig(FIGURES / f"{stem}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(figure)


def audit_scenes():
    root = EVAL / "reconstructed-table1-scenes-v2"
    plan = read_json(root / "plan.json")
    payload = {key: plan[key] for key in ("config", "libero_commit", "scenes")}
    require(plan["status"] == "ready", "Incomplete scene plan")
    require(digest(payload) == plan["plan_hash"], "Invalid scene plan digest")
    scenes = {}
    blocks = {}
    for entry in plan["scenes"]:
        folder = root / entry["path"]
        check_file(folder / "scene.json", entry["metadata_sha256"])
        scene = read_json(folder / "scene.json")
        require(scene["scene_id"] not in scenes, "Duplicate scene ID")
        require(scene["initial_success"] is False, "Initially successful scene")
        for name, expected in scene["files"].items():
            check_file(folder / name, expected)
        require(len(scene["layout"]) == scene["level"], "Wrong distractor count")
        scenes[scene["scene_id"]] = scene
        block = (scene["task_id"], scene["seed"], scene["episode"])
        blocks.setdefault(block, []).append(scene)
    require(len(scenes) == 32 and len(blocks) == 8, "Unexpected scene or block count")
    for block, members in blocks.items():
        require(sorted(s["level"] for s in members) == list(LEVELS), f"Unpaired block {block}")
        require(len({s["files"]["state.npy"] for s in members}) == 1, "Initial-state mismatch")
        require(len({s["layout8_hash"] for s in members}) == 1, "Layout pairing mismatch")
        full = next(s["layout"] for s in members if s["level"] == 8)
        require(all(s["layout"] == full[:s["level"]] for s in members), "Non-nested clutter")
        require(digest(full) == members[0]["layout8_hash"], "Invalid full-layout digest")
    return plan, scenes


def audit_run(folder, variant, budget, plan, scenes):
    require(not (folder / "run-exclusion.json").exists(), "Run was excluded from the matched comparison")
    run = read_json(folder / "run.json")
    require(run["status"] == "complete", f"Incomplete run {folder.name}")
    require(run["plan_hash"] == plan["plan_hash"], "Different scene plan")
    require(run["config"] == plan["config"], "Different evaluation configuration")
    require(run["expected_episodes"] == len(scenes), "Different episode count")
    metadata = run["model_metadata"]
    if variant == "dfa":
        expected_segmenter = read_json(EVIDENCE / "preflight-results/dfa/final/manifest.json")["segmentation"]
        require(metadata["segmentation"] == expected_segmenter and expected_segmenter is not None,
                "DFA evaluation is missing its matched segmentation pipeline")
        require(metadata["preprocessing"]["max_proposals"] == 16, "DFA proposal budget differs")
    else:
        require(metadata["segmentation"] is None and metadata["preprocessing"]["max_proposals"] == 0,
                "Unexpected segmentation in a global-only control")
    checkpoint = EVIDENCE / "preflight-results" / variant
    checkpoint_name = "final" if budget == 10000 else "checkpoints/step-001000"
    if variant == "dfa" and budget == 1000:
        checkpoint_name = "evaluation-checkpoints/step-001000"
    checkpoint /= checkpoint_name
    require(metadata == read_json(checkpoint / "manifest.json"), "Runtime checkpoint manifest mismatch")
    if "recovery" in run:
        recovery = run["recovery"]
        previous = EVAL / Path(recovery["source_directory"]).name
        check_file(previous / "run.json", recovery["source_run_sha256"])
        require(recovery["script_sha256"] == sha256(EVAL / "resume_policy_evaluation.py") == sha256(ROOT / "resume_policy_evaluation.py"),
                "Recovery script provenance differs")
        require(recovery["copied_episodes"] + recovery["new_episodes"] == len(scenes), "Recovery coverage differs")
        require(len(recovery["copied_episode_sha256"]) == recovery["copied_episodes"], "Recovery copy count differs")
        require(recovery["file_descriptor_limit"][0] >= 65536, "Recovery descriptor limit is too low")
        for scene_id, expected in recovery["copied_episode_sha256"].items():
            check_file(previous / scene_id / "episode.json", expected)
            check_file(folder / scene_id / "episode.json", expected)
    if variant == "dfa" and budget == 1000:
        provenance = read_json(checkpoint / "evaluation-materialization.json")
        original = EVIDENCE / "preflight-results/dfa/checkpoints/step-001000/manifest.json"
        original_manifest = read_json(original)
        require(provenance["original_manifest_sha256"] == sha256(original), "Original snapshot manifest differs")
        require(provenance["materialized_manifest_sha256"] == sha256(checkpoint / "manifest.json"),
                "Materialized checkpoint manifest differs")
        require(provenance["original_adapter_file_hashes"] == original_manifest["files"], "Original adapter hashes differ")
        require(all(metadata["files"].get(name) == expected for name, expected in original_manifest["files"].items()),
                "Adapter tensors changed during checkpoint materialization")
    require(metadata["variant"] == variant, "Wrong policy identity")
    require(metadata["training"]["optimizer_steps"] == budget, "Wrong training checkpoint")
    for relative, expected in run["runtime"]["source_sha256"].items():
        check_file(EVIDENCE / "experiment-control/source/dfavla" / relative, expected)
    records = {}
    for path in sorted(folder.glob("*/episode.json")):
        episode = read_json(path)
        scene_id = episode["scene_id"]
        require(scene_id in scenes and scene_id not in records, "Unexpected or duplicate episode")
        require(path.parent.name == scene_id, "Episode directory mismatch")
        require(episode["status"] == "completed" and type(episode["success"]) is bool, "Invalid outcome")
        require(episode["plan_hash"] == plan["plan_hash"], "Episode plan mismatch")
        require(episode["evidence_type"] == "real_policy_rollout", "Unexpected evidence type")
        for key in ("task_id", "seed", "episode", "level", "layout8_hash"):
            require(episode[key] == scenes[scene_id][key], f"Scene field mismatch {key}")
        steps = episode["steps"]
        require(0 < steps <= plan["config"]["max_steps"], "Invalid control-step count")
        check_file(path.parent / "actions.npy", episode["actions_sha256"])
        actions = np.load(path.parent / "actions.npy", allow_pickle=False)
        require(actions.shape == (steps, 7), "Wrong action-array dimensions")
        require(np.isfinite(actions).all() and np.max(np.abs(actions)) <= 1.00001, "Invalid actions")
        inference = np.asarray(episode["inference_ms"])
        control = np.asarray(episode["control_ms"])
        require(inference.shape == control.shape == (steps,), "Timing count mismatch")
        require(np.isfinite(inference).all() and np.all(inference > 0), "Invalid policy timing")
        require(np.isfinite(control).all() and np.all(control >= inference), "Invalid control timing")
        require("step0000.png" in episode["frames"], "Missing initial frame")
        for name, expected in episode["frames"].items():
            check_file(path.parent / name, expected)
        records[scene_id] = episode
    require(set(records) == set(scenes), "Missing scene outcomes")
    journal = [json.loads(line) for line in (folder / "episodes.jsonl").read_text().splitlines()]
    require(len(journal) == len(records), "Journal length mismatch")
    require({e["scene_id"]: e for e in journal} == records, "Journal disagrees with episode files")
    return run, records


def audit_training():
    reports, chains, order_hashes = {}, [], set()
    source_root = EVIDENCE / "experiment-control"
    source_hashes = read_json(source_root / "source_hashes.json")
    for relative, expected in source_hashes.items():
        check_file(source_root / relative, expected)
    remote_root = EVIDENCE / "preflight-results/remote_code"
    remote_hashes = read_json(EVIDENCE / "preflight-results/remote_code_hashes.json")
    for relative, expected in remote_hashes.items():
        check_file(remote_root / relative, expected)
    provenance = read_json(EVAL / "model-code-provenance.json")
    require(provenance["verified_against_training_archive"] and provenance["source_files"] == remote_hashes,
            "Live evaluation model-code provenance differs from training archive")
    expected_refs = {
        "models--openvla--openvla-7b-finetuned-libero-spatial/refs/main": "962318cec55ac10993ff0f5f43eda9a270b4c873",
        "models--openvla--openvla-7b/refs/main": "47a0ec7fc4ec123775a391911046cf33cf9ed83f",
    }
    require(provenance["cached_hub_refs"] == expected_refs and provenance["evaluation_hf_hub_offline"],
            "Unexpected evaluation model-cache references")
    for variant in VARIANTS:
        folder = EVIDENCE / "preflight-results" / variant
        config = read_json(folder / "run_config.json")
        complete = read_json(folder / "completed.json")
        logs = [json.loads(line) for line in (folder / "train.jsonl").read_text().splitlines()]
        require([e["optimizer_step"] for e in logs] == list(range(1, 10001)), "Incomplete training log")
        require(complete["optimizer_steps"] == config["max_steps"] == 10000, "Incomplete training")
        require(complete["micro_steps"] == 160000 and config["seed"] == 0, "Unexpected training configuration")
        require(all(e["micro_step"] == e["optimizer_step"] * 16 for e in logs), "Accumulation mismatch")
        require(all(np.isfinite(e["loss"]) and np.isfinite(e["action_token_accuracy"]) for e in logs), "Nonfinite training metric")
        chains.append([e["data_chain"] for e in logs])
        order_hashes.add(sha256(folder / "input_order.jsonl"))
        report = {"optimizer_steps": 10000, "seed": config["seed"],
                  "training_hours": complete["elapsed_seconds"] / 3600,
                  "input_order_logged_microbatches": len((folder / "input_order.jsonl").read_text().splitlines())}
        for budget in (1000, 10000):
            window = logs[budget - 100:budget]
            report[str(budget)] = {key: float(np.mean([e[key] for e in window]))
                                   for key in ("loss", "action_token_accuracy")}
        reports[variant] = report
    require(len(order_hashes) == 1 and chains[0] == chains[1] == chains[2], "Training data-order mismatch")
    return {"variants": reports, "matching_input_order_sha256": next(iter(order_hashes)),
            "matching_optimizer_step_data_chains": 10000,
            "verified_training_source_files": len(source_hashes),
            "verified_remote_model_source_files": len(remote_hashes),
            "scope": "Input-order files log the first 128 microbatches; data chains match at every logged optimizer step"}


def timing_summary(records, key):
    values = np.concatenate([e[key] for e in records.values()])
    trimmed = np.concatenate([e[key][1:] for e in records.values()])
    episode_medians = [float(np.median(e[key])) for e in records.values()]
    return {
        "actions": len(values), "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "excluding_first_step_median_ms": float(np.median(trimmed)),
        "excluding_first_step_p95_ms": float(np.percentile(trimmed, 95)),
        "median_episode_median_ms": float(np.median(episode_medians)),
    }


def paired_contrast(first, second):
    first_only = sum(first[k]["success"] and not second[k]["success"] for k in first)
    second_only = sum(second[k]["success"] and not first[k]["success"] for k in first)
    blocks = {}
    for key, episode in first.items():
        block = f"task{episode['task_id']:02d}_ep{episode['episode']:03d}"
        blocks[block] = blocks.get(block, 0) + int(episode["success"]) - int(second[key]["success"])
    return {"first_only": first_only, "second_only": second_only,
            "difference_percentage_points": (first_only - second_only) / len(first) * 100,
            "block_success_count_differences": blocks}


def audit_replays(runs, plan):
    root = EVAL / "replay-verification-v2"
    if not (root / "replay-run.json").exists():
        return {"status": "pending"}
    report = read_json(root / "replay-run.json")
    require(report["status"] == "complete" and report["verified_episodes"] == report["expected_episodes"] == 192,
            "Replay verification is incomplete")
    require(len(runs) == 6 and report["plan_hash"] == plan["plan_hash"], "Replay and policy-run scope differs")
    require(report["script_sha256"] == sha256(EVAL / "replay_saved_actions.py") == sha256(ROOT / "replay_saved_actions.py"),
            "Replay script provenance differs")
    expected = {}
    for (variant, budget), (_, episodes) in runs.items():
        name = ("reconstructed-1k-" if budget == 1000 else "reconstructed-") + variant
        for scene_id, episode in episodes.items():
            expected[name, scene_id] = episode
    journal = {(e["original_run"], e["scene_id"]): e for e in report["episodes"]}
    require(len(report["episodes"]) == len(journal) == 192 and set(journal) == set(expected), "Replay journal scope differs")
    seen = set()
    for path in sorted(root.glob("*/*/replay.json")):
        record = read_json(path)
        key = record["original_run"], record["scene_id"]
        require(key in expected and key not in seen, "Unexpected or duplicate replay")
        seen.add(key)
        episode = expected[key]
        original = EVAL / key[0] / key[1] / "episode.json"
        require(record["status"] == "verified" and record["plan_hash"] == plan["plan_hash"], "Unverified replay")
        require(record["original_episode_sha256"] == sha256(original), "Original episode changed after replay")
        require(record["actions_sha256"] == episode["actions_sha256"], "Replay action source differs")
        require(record["success"] == episode["success"] and record["steps"] == episode["steps"], "Replay outcome differs")
        require(record["first_success_step"] == (episode["steps"] if episode["success"] else None), "Replay success step differs")
        require(record["initial_frame_matches"] and record["frames"]["step0000.png"] == episode["frames"]["step0000.png"],
                "Replay initial image differs")
        final = f"step{episode['steps']:04d}.png"
        require(final in record["frames"], "Missing replay terminal frame")
        if final in episode["frames"]:
            require(record["frames"][final] == episode["frames"][final], "Replay original terminal image differs")
        for name, expected_hash in record["frames"].items():
            check_file(path.parent / name, expected_hash)
        require(journal[key]["success"] == episode["success"] and journal[key]["steps"] == episode["steps"],
                "Replay journal outcome differs")
    require(seen == set(expected), "Missing replay files")
    return {"status": "verified", "episodes": len(seen), "script_sha256": report["script_sha256"],
            "illustrated_scene_ids": report["illustrated_scene_ids"]}


def audit_token_selection(plan, scenes):
    root = EVAL / "token-selection-diagnostic-10k"
    if not (root / "diagnostic.json").exists():
        return {"status": "pending"}, []
    report = read_json(root / "diagnostic.json")
    require(report["status"] == "complete" and report["plan_hash"] == plan["plan_hash"], "Incomplete token diagnostic")
    require(report["script_sha256"] == sha256(ROOT / "diagnose_token_selection.py") == sha256(EVAL / "diagnose_token_selection.py"),
            "Token-diagnostic source differs")
    check_file(EVIDENCE / "preflight-results/dfa/final/manifest.json", report["checkpoint_manifest_sha256"])
    records = report["records"]
    require(len(records) == 32 and len({r["scene_id"] for r in records}) == 32, "Duplicate or missing diagnostic scenes")
    require({r["scene_id"] for r in records} == set(scenes), "Diagnostic scene scope differs")
    for record in records:
        scene_id = record["scene_id"]
        require(record["task_id"] == scenes[scene_id]["task_id"] and record["level"] == scenes[scene_id]["level"],
                "Diagnostic scene identity differs")
        original = read_json(EVAL / "reconstructed-dfa" / scene_id / "episode.json")
        require(record["first_action_matches_rollout"] is True and record["rollout_success"] == original["success"],
                "Diagnostic prediction check differs")
        require(record["initial_frame_sha256"] == original["frames"]["step0000.png"], "Diagnostic initial frame differs")
        check_file(root / scene_id / "step0000.png", record["initial_frame_sha256"])
        check_file(root / scene_id / "policy-input.png", record["policy_input_sha256"])
        require(read_json(root / scene_id / "selection.json") == record, "Diagnostic record files disagree")
        indices = record["selected_indices"]
        require(len(indices) == len(set(indices)) == 5 and indices == sorted(indices), "Invalid diagnostic selection")
        require(all(0 <= index < 256 + len(record["candidate_boxes"]) for index in indices), "Selected candidate index is invalid")
        require(record["local_selected_K5"] == sum(index >= 256 for index in indices), "Selected token-type count differs")
        scores = np.asarray(record["selected_scores"])
        require(scores.shape == (5,) and np.isfinite(scores).all(), "Invalid recorded selection scores")
        gates = np.asarray(record["gates"])
        require(gates.shape == (5,) and np.isfinite(gates).all() and np.all((gates >= 0) & (gates <= 1)), "Invalid recorded gates")
        require(np.isclose(np.mean(gates), record["gate_mean"]), "Recorded gate mean differs")
        for budget in (5, 16, 32, 64):
            require(0 <= record[f"local_candidates_in_top{budget}"] <= min(budget, record["local_candidates"]),
                    "Invalid local ranking count")
    local_frames = sum(r["local_selected_K5"] > 0 for r in records)
    local_fraction = sum(r["local_selected_K5"] for r in records) / (len(records) * 5)
    require(local_frames == report["frames_with_local_selected_K5"] and local_fraction == report["local_slot_fraction_K5"],
            "Token-diagnostic summary differs from records")
    ranks = [r["best_local_rank"] for r in records if r["best_local_rank"] is not None]
    summary = {"status": "verified", "observations": len(records), "first_action_checks": len(records),
               "frames_with_local_selected_K5": local_frames, "local_slot_fraction_K5": local_fraction,
               "local_candidate_count_distribution": dict(Counter(r["local_candidates"] for r in records)),
               "best_local_rank_min": min(ranks) if ranks else None, "best_local_rank_max": max(ranks) if ranks else None,
               "source_script_sha256": report["script_sha256"],
               "scope": "All 32 initial observations, with matching first actions; later control steps were not inspected"}
    fields = ["scene_id", "task_id", "level", "local_candidates", "local_selected_K5", "best_local_rank", "gate_mean"]
    with (ROOT / "token-selection-results.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    return summary, records


def render_token_selection(records):
    first = sorted(records, key=lambda r: r["scene_id"])[0]
    figure, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw={"width_ratios": [1, 1.15]})
    image_path = EVAL / "token-selection-diagnostic-10k" / first["scene_id"] / "policy-input.png"
    rgb = plt.imread(image_path)
    height, width = rgb.shape[:2]
    axes[0].imshow(rgb, interpolation="none")
    for index in first["selected_indices"]:
        if index < 256:
            x, y = index % 16 * width / 16, index // 16 * height / 16
            box_width, box_height, color = width / 16, height / 16, "#0072B2"
        else:
            x1, y1, x2, y2 = first["candidate_boxes"][index - 256]
            x, y = x1 * width, y1 * height
            box_width, box_height, color = (x2 - x1) * width, (y2 - y1) * height, "#D55E00"
        axes[0].add_patch(Rectangle((x, y), box_width, box_height, fill=False, edgecolor=color, linewidth=1.4))
    axes[0].set_title("Selected visual tokens")
    axes[0].axis("off")
    blocks = sorted({(r["task_id"], scenes_episode(r["scene_id"])) for r in records})
    for index, block in enumerate(blocks):
        members = sorted((r for r in records if (r["task_id"], scenes_episode(r["scene_id"])) == block), key=lambda r: r["level"])
        jitter = (index - 3.5) * .055
        axes[1].plot([r["level"] + jitter for r in members], [r["best_local_rank"] for r in members],
                     "o-", color="#0072B2", linewidth=.65, markersize=3, alpha=.65)
    axes[1].axhline(5, color="#D55E00", linestyle="--", linewidth=1)
    axes[1].text(4.2, 14, "Top-5 boundary", fontsize=8, color="#D55E00")
    axes[1].set(xlabel="Added distractor objects", ylabel="Rank of best local candidate",
                xticks=LEVELS, ylim=(0, 272), yticks=[1, 64, 128, 192, 256],
                title="All 32 initial observations")
    axes[1].grid(axis="y", alpha=.2)
    figure.tight_layout()
    save_figure(figure, "token-selection-diagnostic")


def scenes_episode(scene_id):
    return scene_id.split("_ep", 1)[1].split("_", 1)[0]


def render_success(runs):
    budgets = [budget for budget in (1000, 10000) if all((v, budget) in runs for v in VARIANTS)]
    figure, axes = plt.subplots(1, len(budgets), figsize=(3.5 * len(budgets), 3.0), squeeze=False)
    for axis, budget in zip(axes[0], budgets):
        for variant in VARIANTS:
            episodes = runs[variant, budget][1]
            counts = [sum(e["success"] for e in episodes.values() if e["level"] == level) for level in LEVELS]
            axis.plot(LEVELS, np.asarray(counts) / 8 * 100, marker=MARKERS[variant], color=COLORS[variant],
                      linewidth=1.7, label=LABELS[variant])
        axis.set(title=f"{budget:,} training steps", xlabel="Added distractor objects", xticks=LEVELS,
                 ylim=(-3, 103), yticks=[0, 25, 50, 75, 100])
        axis.grid(axis="y", alpha=.2)
    axes[0, 0].set_ylabel("Task success (%)")
    handles, labels = axes[0, -1].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, fontsize=8, loc="upper center",
                  bbox_to_anchor=(.5, 1.10), ncol=3)
    figure.text(.5, -.025, "8 episodes per point · 1 training seed",
                ha="center", fontsize=8)
    figure.tight_layout()
    save_figure(figure, "simulation-success")


def render_latency(runs, summaries):
    figure, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for x, variant in enumerate(VARIANTS):
        stats = summaries[variant + "-10000"]["policy_timing"]
        axes[0].vlines(x, stats["median_ms"], stats["p95_ms"], color=COLORS[variant], linewidth=2)
        axes[0].scatter([x], [stats["median_ms"]], color=COLORS[variant], marker="o", zorder=3)
        axes[0].scatter([x], [stats["p95_ms"]], color=COLORS[variant], marker="_", zorder=3)
        episodes = runs[variant, 10000][1]
        medians = [np.median(e["inference_ms"]) for e in episodes.values()]
        jitter = np.linspace(-.16, .16, len(medians))
        axes[1].scatter(x + jitter, medians, color=COLORS[variant], s=12, alpha=.7)
        axes[1].plot([x - .21, x + .21], [np.median(medians)] * 2, color="black", linewidth=1.4)
    for axis in axes:
        axis.set(xticks=range(3), xticklabels=[LABELS[v] for v in VARIANTS], xlim=(-.5, 2.5), ylim=(0, None))
        axis.grid(axis="y", alpha=.2)
        axis.tick_params(axis="x", labelsize=8)
    axes[0].set(title="All actions: median and p95", ylabel="Full policy latency (ms)")
    axes[1].set(title="Episode medians (32 per policy)", ylabel="Full policy latency (ms)")
    figure.text(.5, -.025, "NVIDIA A40 · 10,000-step models · segmentation and action decoding included",
                ha="center", fontsize=8)
    figure.tight_layout()
    save_figure(figure, "simulation-latency")


def render_scenes(runs):
    episodes = runs["dense", 10000][1]
    first = episodes[sorted(episodes)[0]]
    selected = sorted((e for e in episodes.values()
                       if (e["task_id"], e["seed"], e["episode"]) ==
                       (first["task_id"], first["seed"], first["episode"])), key=lambda e: e["level"])
    figure, axes = plt.subplots(1, 4, figsize=(7.0, 2.0))
    for axis, episode in zip(axes, selected):
        path = EVAL / "reconstructed-dense" / episode["scene_id"] / "step0000.png"
        axis.imshow(plt.imread(path), interpolation="none")
        axis.set_title(f"{episode['level']} added distractors")
        axis.axis("off")
    figure.tight_layout(pad=.4)
    save_figure(figure, "simulation-scenes")
    selection = {"scene_ids": [e["scene_id"] for e in selected],
                 "selection_rule": "Lexicographically first task/initial-state block, all four clutter levels",
                 "frame": "Recorded step0000.png after settling, before policy actions",
                 "pixel_provenance": "Original simulator frames; hashes checked against episode records",
                 "scope": "Scene setup illustration; task performance is reported over all episodes"}
    (FIGURES / "simulation-scenes-provenance.json").write_text(json.dumps(selection, indent=2) + "\n")


def main():
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    plan, scenes = audit_scenes()
    training = audit_training()
    runs, summaries, rows = {}, {}, []
    for budget in (1000, 10000):
        for variant in VARIANTS:
            prefix = "reconstructed-1k-" if budget == 1000 else "reconstructed-"
            folder = EVAL / (prefix + variant)
            if not (folder / "run.json").is_file():
                continue
            if read_json(folder / "run.json")["status"] != "complete":
                continue
            run, episodes = audit_run(folder, variant, budget, plan, scenes)
            runs[variant, budget] = run, episodes
            summary = {"successes": sum(e["success"] for e in episodes.values()), "episodes": len(episodes),
                       "policy_timing": timing_summary(episodes, "inference_ms"),
                       "control_timing": timing_summary(episodes, "control_ms"),
                       "episodes_without_terminal_frame": sum(f"step{e['steps']:04d}.png" not in e["frames"] for e in episodes.values())}
            summaries[f"{variant}-{budget}"] = summary
            row = {"policy": LABELS[variant], "optimizer_steps": budget}
            for level in LEVELS:
                row[f"successes_d{level}"] = sum(e["success"] for e in episodes.values() if e["level"] == level)
            row.update(successes=summary["successes"], episodes=summary["episodes"],
                       policy_median_ms=summary["policy_timing"]["median_ms"],
                       policy_p95_ms=summary["policy_timing"]["p95_ms"])
            rows.append(row)
    initial_hashes = {}
    for _, episodes in runs.values():
        for scene_id, episode in episodes.items():
            initial_hashes.setdefault(scene_id, set()).add(episode["frames"]["step0000.png"])
    require(all(len(hashes) == 1 for hashes in initial_hashes.values()), "Initial rendered frames differ across policies")
    contrasts = {}
    for budget in (1000, 10000):
        if all((v, budget) in runs for v in VARIANTS):
            contrasts[f"dfa-minus-sparse_global-{budget}"] = paired_contrast(runs["dfa", budget][1], runs["sparse_global", budget][1])
            contrasts[f"dfa-minus-dense-{budget}"] = paired_contrast(runs["dfa", budget][1], runs["dense", budget][1])
    for variant in VARIANTS:
        if (variant, 1000) in runs and (variant, 10000) in runs:
            contrasts[f"{variant}-10000-minus-1000"] = paired_contrast(runs[variant, 10000][1], runs[variant, 1000][1])
    replay = audit_replays(runs, plan)
    token_selection, token_records = audit_token_selection(plan, scenes)
    report = {"plan_hash": plan["plan_hash"], "audited_complete_runs": len(runs), "replay": replay,
              "token_selection_diagnostic": token_selection,
              "analysis_versions": {"numpy": np.__version__, "matplotlib": matplotlib.__version__},
              "expected_runs": 6, "runs": summaries, "paired_contrasts": contrasts, "training": training,
              "excluded_runs": [{"directory": "reconstructed-1k-dfa-without-segmenter",
                                 "reason": "Intermediate manifest omitted segmentation; global-only inference on DFA-trained weights"}],
              "limitations": ["One training seed", "Eight task/initial-state blocks across four clutter levels",
                              "Reconstructed scene plan; original Table 1 manifest unavailable",
                              "Action files verified structurally and by hash; success values come from simulator logs",
                              "Timing includes all measured policy actions; first-step-excluded sensitivity also reported"]}
    (ROOT / "simulation-audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    with (ROOT / "simulation-results.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    render_success(runs)
    render_latency(runs, summaries)
    render_scenes(runs)
    if token_records:
        render_token_selection(token_records)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
