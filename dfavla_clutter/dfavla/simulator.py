import os
from pathlib import Path

import numpy as np
from PIL import Image

from .core import file_hash, read_json, write_json


def configure_libero(repo, config_dir):
    """Set config BEFORE importing LIBERO, avoiding its interactive home-directory prompt."""
    repo, config_dir = Path(repo).resolve(), Path(config_dir).resolve()
    if os.name == "nt":
        # MuJoCo's Windows OBJ loader can exhaust the CRT's default 512 streams
        # across repeated scene compilation. Raise the process-local ceiling.
        import ctypes
        ctypes.CDLL("ucrtbase")._setmaxstdio(8192)
    root = repo / "libero" / "libero"
    if not (root / "bddl_files").is_dir():
        raise FileNotFoundError(f"Not a LIBERO source checkout: {repo}")
    config_dir.mkdir(parents=True, exist_ok=True)
    import yaml
    paths = {"benchmark_root": str(root), "bddl_files": str(root / "bddl_files"),
             "init_states": str(root / "init_files"), "assets": str(root / "assets"),
             "datasets": str(repo / "datasets")}
    (config_dir / "config.yaml").write_text(yaml.safe_dump(paths), encoding="utf8")
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    import sys
    sys.path.insert(0, str(repo))


def get_suite(name="libero_spatial"):
    from libero.libero import benchmark
    return benchmark.get_benchmark_dict()[name](task_order_index=0)


def make_env(task, resolution=256):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=resolution,
                             camera_widths=resolution, camera_names=["agentview", "robot0_eye_in_hand"])
    return env, bddl


def geometry(env):
    """Protect all task objects/fixtures and low robot geoms with conservative spheres."""
    m, d = env.sim.model, env.sim.data
    z = float(env.env.workspace_offset[2])
    pos = np.asarray(env.env.workspace_offset)
    full = np.asarray(env.env.table_full_size)
    # Restrict to table center, keeping space near the mounted arm free.
    bounds = (float(pos[0] - min(full[0] / 2 - .06, .42)), float(pos[0] + min(full[0] / 2 - .06, .35)),
              float(pos[1] - min(full[1] / 2 - .06, .40)), float(pos[1] + min(full[1] / 2 - .06, .40)), z)
    prefixes = tuple(env.env.objects_dict) + tuple(env.env.fixtures_dict)
    obstacles = []
    for gid in range(m.ngeom):
        name = m.geom_id2name(gid) or ""
        radius = float(m.geom_rbound[gid])
        xyz = d.geom_xpos[gid]
        task_geom = any(name.startswith(p + "_") for p in prefixes)
        robot_geom = name.startswith(("robot", "gripper")) and xyz[2] - radius < z + .12
        if task_geom or robot_geom:
            # MuJoCo's compiled local bounding box accounts for shape dimensions;
            # project it into world XY instead of inflating a tall object's footprint
            # by its height (which a 3D bounding sphere would do).
            aabb = m._model.geom_aabb[gid]
            rot = d.geom_xmat[gid].reshape(3, 3)
            center = xyz + rot @ aabb[:3]
            half_world = np.abs(rot) @ aabb[3:]
            xy_radius = float(np.hypot(half_world[0], half_world[1]))
            obstacles.append((float(center[0]), float(center[1]), max(xy_radius, .005)))
    # Protect explicit target regions too, including an empty placement destination.
    for region in env.env.parsed_problem["regions"].values():
        if region.get("target") == "main_table":
            for x1, y1, x2, y2 in region["ranges"]:
                obstacles.append((pos[0] + (x1 + x2) / 2, pos[1] + (y1 + y2) / 2,
                                  float(np.hypot(x2 - x1, y2 - y1) / 2)))
    return bounds, obstacles


def restore(env, xml, state):
    expected = len(state)
    env.reset_from_xml_string(xml)
    if len(env.get_sim_state()) != expected:
        raise RuntimeError("Clutter changed the state dimension; official initial state cannot be restored")
    return env.set_init_state(state)


def camera_visibility(env, margin=.07):
    """Reject any candidate whose bounding box leaves the camera frustum.

    This is a geometric field-of-view test, not a proof of no occlusion.
    """
    sim = env.sim
    cid = sim.model.camera_name2id("agentview")
    pos = sim.data.cam_xpos[cid].copy()
    rotation = sim.data.cam_xmat[cid].reshape(3, 3).copy()
    tan_half = np.tan(np.deg2rad(sim.model.cam_fovy[cid]) / 2)

    def visible(o):
        center = np.array([o['x'], o['y'], o['z']])
        for dx in (-o['radius'], o['radius']):
            for dy in (-o['radius'], o['radius']):
                for dz in (-o['height'] / 2, o['height'] / 2):
                    camera = rotation.T @ (center + [dx, dy, dz] - pos)
                    if camera[2] >= 0:
                        return False
                    uv = .5 + camera[:2] / (-camera[2] * 2 * tan_half)
                    if np.any(uv < margin) or np.any(uv > 1 - margin):
                        return False
        return True
    return visible


def save_frame(env, path, resolution):
    """Native offscreen RGB render; no resizing, screen capture or generative enhancement."""
    rgb = env.sim.render(width=resolution, height=resolution, camera_name="agentview", depth=False)
    # Match official OpenVLA LIBERO orientation; rotation preserves native pixels.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(rgb[::-1, ::-1])).save(path)


def load_scene(scene_dir):
    scene_dir = Path(scene_dir)
    meta = read_json(scene_dir / "scene.json")
    for name, expected in meta["files"].items():
        if file_hash(scene_dir / name) != expected:
            raise ValueError(f"Scene integrity check failed: {scene_dir / name}")
    return meta, (scene_dir / "scene.xml").read_text(encoding="utf8"), np.load(scene_dir / "state.npy")
