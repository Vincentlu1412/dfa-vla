import importlib.metadata
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from .clutter import inject_xml, sample_layout
from .core import checked_action, digest, episode_seed, file_hash, read_json, seed_all, validate_config, write_json
from .simulator import configure_libero, geometry, get_suite, load_scene, make_env, restore, save_frame, camera_visibility


def revision(repo):
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def runtime_info():
    import torch
    return {"platform": platform.platform(), "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cuda": torch.version.cuda,
            "source_sha256": {str(p.relative_to(Path(__file__).parent)): file_hash(p) for p in sorted(Path(__file__).parent.rglob('*.py'))},
            "packages": {x: importlib.metadata.version(x) for x in ("numpy", "torch", "robosuite", "mujoco")}}


def prepare(config, out, libero):
    c = validate_config(read_json(config))
    out = Path(out)
    if out.exists():
        raise FileExistsError("Use a new output directory; scene plans are immutable")
    out.mkdir(parents=True)
    configure_libero(libero, out / ".libero")
    suite = get_suite(c['suite'])
    plan = {"config": c, "libero_commit": revision(libero), "runtime": runtime_info(),
            "status": "preparing", "scenes": [], "evidence_type": "simulator_scene_validation"}
    write_json(out / "plan.json", plan)
    for task_id in c["task_ids"]:
        task = suite.get_task(task_id)
        states = suite.get_task_init_states(task_id)
        if c["episodes_per_task_seed"] > len(states):
            raise ValueError("Not enough distinct official initial states")
        for seed in c["seeds"]:
            for ep in range(c["episodes_per_task_seed"]):
                ep_seed = episode_seed(seed, task_id, ep)
                seed_all(ep_seed)
                env, bddl = make_env(task, c["policy_resolution"])
                try:
                    env.seed(c["env_seed"])
                    env.reset()
                    state = np.asarray(states[ep], dtype=np.float64)
                    env.set_init_state(state)
                    xml = env.sim.model.get_xml()
                    if c['levels'] == [0]:
                        layout = []
                    else:
                        bounds, obstacles = geometry(env)
                        layout = sample_layout(ep_seed, bounds, obstacles, c["placement_clearance_m"], visible=camera_visibility(env))
                    for level in c["levels"]:
                        name = f"task{task_id:02d}_seed{seed}_ep{ep:03d}_d{level}"
                        folder = out / "scenes" / name
                        folder.mkdir(parents=True)
                        scene_xml = inject_xml(
                            xml,
                            layout,
                            level,
                            c["frame_resolution"],
                            physics=c["distractor_physics"],
                        )
                        restore(env, scene_xml, state)
                        if env.check_success():
                            raise RuntimeError(f"Already successful initial state: {name}")
                        # No settle or policy actions before the paired initial frame.
                        save_frame(env, folder / "initial.png", c["frame_resolution"])
                        np.save(folder / "state.npy", state)
                        (folder / "scene.xml").write_text(scene_xml, encoding="utf8")
                        meta = {"scene_id": name, "task_id": task_id, "task_name": task.name,
                                "instruction": task.language, "seed": seed, "episode": ep,
                                "episode_seed": ep_seed, "level": level, "layout": layout[:level],
                                "layout8_hash": digest(layout), "bddl_sha256": file_hash(bddl),
                                "physics": c["distractor_physics"], "initial_success": False,
                                "files": {n: file_hash(folder / n) for n in ("scene.xml", "state.npy", "initial.png")}}
                        write_json(folder / "scene.json", meta)
                        plan["scenes"].append({"path": f"scenes/{name}", "metadata_sha256": file_hash(folder / "scene.json")})
                        write_json(out / "plan.json", plan)
                        print(f"Validated {name}", flush=True)
                finally:
                    env.close()
    plan["status"] = "ready"
    plan["plan_hash"] = digest({"config": c, "libero_commit": plan["libero_commit"], "scenes": plan["scenes"]})
    write_json(out / "plan.json", plan)
    return plan


def verify_plan(root):
    root = Path(root)
    plan = read_json(root / "plan.json")
    if plan["status"] != "ready":
        raise ValueError("Scene preparation was incomplete; no evaluation is permitted")
    expected = digest({"config": plan["config"], "libero_commit": plan["libero_commit"], "scenes": plan["scenes"]})
    if expected != plan["plan_hash"]:
        raise ValueError("Plan hash mismatch")
    for s in plan["scenes"]:
        if file_hash(root / s["path"] / "scene.json") != s["metadata_sha256"]:
            raise ValueError("Scene metadata hash mismatch")
    return plan


def synchronize():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def evaluate(args):
    from .adapters import OpenVLA, load_dfa
    root = Path(args.scenes)
    plan = verify_plan(root)
    c = plan["config"]
    # Check for missing DFA assets before creating a results directory.
    if args.model == "dfa":
        policy, model_meta = load_dfa(
            args.factory,
            args.checkpoint,
            args.device,
            top_k_override=getattr(args, "top_k_override", None),
        )
    else:
        policy = OpenVLA(args.checkpoint, args.revision, args.device, args.attention, suite=c['suite'])
        model_meta = {"method": "OpenVLA", "checkpoint": args.checkpoint, "revision": args.revision,
                      "attention": args.attention, "dtype": "bfloat16", "center_crop_area": .9,
                      "training": "official suite fine-tuned checkpoint; one checkpoint", "suite":c['suite']}
    out = Path(args.out)
    if out.exists():
        raise FileExistsError("Use a new results directory; do not mix or overwrite runs")
    out.mkdir(parents=True)
    configure_libero(args.libero, out / ".libero")
    if revision(args.libero) != plan["libero_commit"]:
        raise ValueError("LIBERO commit differs from prepared scenes")
    suite = get_suite(c['suite'])
    run = {"model": args.model, "model_metadata": model_meta, "plan_hash": plan["plan_hash"],
           "config": c, "runtime": runtime_info(), "status": "running",
           "evidence_type": "real_policy_rollout", "expected_episodes": len(plan["scenes"])}
    write_json(out / "run.json", run)
    for s in plan["scenes"]:
        meta, xml, state = load_scene(root / s["path"])
        epdir = out / meta["scene_id"]
        epdir.mkdir()
        record = {k: meta[k] for k in ("scene_id", "task_id", "seed", "episode", "level", "layout8_hash")}
        record.update(model=args.model, plan_hash=plan["plan_hash"], status="error", success=None,
                      steps=0, inference_ms=[], control_ms=[], evidence_type="real_policy_rollout")
        env = None
        try:
            seed_all(meta["episode_seed"])
            policy.reset(seed=meta["episode_seed"], instruction=meta["instruction"])
            env, _ = make_env(suite.get_task(meta["task_id"]), c["policy_resolution"])
            env.seed(c["env_seed"])
            obs = restore(env, xml, state)
            for _ in range(c["settle_steps"]):
                obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
            if env.check_success():
                raise RuntimeError("Task became successful during no-op settling; invalid trial")
            save_frame(env, epdir / "step0000.png", c["frame_resolution"])
            actions = []
            for step in range(1, c["max_steps"] + 1):
                synchronize()
                start = time.perf_counter()
                action = checked_action(policy.predict(obs))
                synchronize()
                predicted = time.perf_counter()
                obs, reward, done, info = env.step(action.tolist())
                end = time.perf_counter()
                record["inference_ms"].append((predicted - start) * 1000)
                record["control_ms"].append((end - start) * 1000)
                actions.append(action.tolist())
                success = bool(env.check_success())  # horizon 'done' alone is not success
                record["steps"] = step
                if step in c["frame_steps"] or success or done:
                    save_frame(env, epdir / f"step{step:04d}.png", c["frame_resolution"])
                if success or done:
                    break
            record.update(status="completed", success=success)
            np.save(epdir / "actions.npy", np.asarray(actions))
            record["actions_sha256"] = file_hash(epdir / "actions.npy")
            record["frames"] = {p.name: file_hash(p) for p in epdir.glob("step*.png")}
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            write_json(epdir / "episode.json", record)
            run["status"] = "error"
            write_json(out / "run.json", run)
            raise
        finally:
            if env is not None:
                env.close()
        write_json(epdir / "episode.json", record)
        with (out / "episodes.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")
        print(f'{meta["scene_id"]}: success={record["success"]}', flush=True)
    run["status"] = "complete"
    write_json(out / "run.json", run)
