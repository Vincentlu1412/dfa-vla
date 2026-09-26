import hashlib
import json
import random
from pathlib import Path

import numpy as np


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def episode_seed(seed, task, episode):
    return int(digest([seed, task, episode])[:8], 16)


def validate_config(c):
    horizons = {"libero_spatial":220,"libero_object":280,"libero_goal":300,"libero_10":520}
    if c["suite"] not in horizons:
        raise ValueError("Unknown suite; LIBERO-Long is registered as libero_10")
    if c["levels"] not in ([0], [0, 3, 5, 8]):
        raise ValueError("Use clean [0] or clutter [0,3,5,8]")
    if c["levels"] != [0] and c["suite"] != "libero_spatial":
        raise ValueError("Clutter placement is validated only for Spatial tabletop tasks")
    if not 1 <= c["episodes_per_task_seed"] <= 50:
        raise ValueError("Use 1..50 distinct official initial-state indices")
    for key in ("task_ids", "seeds"):
        if not c[key] or len(set(c[key])) != len(c[key]):
            raise ValueError(f"Empty or duplicate {key}")
    if any(t not in range(10) for t in c["task_ids"]):
        raise ValueError("Task index outside 0..9")
    if c["distractor_physics"] not in {"anchored_collidable", "anchored_visual_only"}:
        raise ValueError("Unsupported distractor physics")
    if c["policy_resolution"] != 256 or c["max_steps"] != horizons[c['suite']] or c["settle_steps"] != 10:
        raise ValueError("Keep official suite observation/horizon/settling defaults")
    return c


def checked_action(action):
    a = np.asarray(action, dtype=np.float64)
    if a.shape != (7,) or not np.isfinite(a).all():
        raise ValueError("Adapter must return a finite (7,) LIBERO OSC_POSE action")
    if np.any(np.abs(a) > 1.00001):
        raise ValueError("LIBERO normalized control action must lie in [-1,1]; no silent clipping")
    return a
