"""Adapters always return simulator-ready normalized OSC_POSE actions."""
import importlib
import re
from pathlib import Path

import numpy as np

from .core import checked_action, file_hash, read_json


class MissingDFAImplementation(RuntimeError):
    pass


def load_dfa(spec, checkpoint, device, top_k_override=None):
    if not spec or not checkpoint:
        raise MissingDFAImplementation("DFA-VLA needs --factory module:function and --checkpoint directory. See docs/ADAPTER.md; no fallback policy is allowed.")
    checkpoint = Path(checkpoint)
    manifest = read_json(checkpoint / "manifest.json")
    for key in ("method", "training", "preprocessing", "action_convention", "files"):
        if not manifest.get(key):
            raise ValueError(f"Checkpoint manifest missing {key}")
    if not str(manifest["method"]).startswith("DFA-VLA"):
        raise ValueError("Wrong method")
    if manifest["action_convention"] not in {
        "libero_osc_pose_normalized",
        "openvla_action_tokens_then_libero_gripper_conversion",
    }:
        raise ValueError("Wrong action convention")
    for name, expected in manifest["files"].items():
        if file_hash(checkpoint / name) != expected:
            raise ValueError(f"Checkpoint hash mismatch: {name}")
    module, name = spec.split(":")
    policy = getattr(importlib.import_module(module), name)(checkpoint=str(checkpoint), device=device)
    if not callable(getattr(policy, "reset", None)) or not callable(getattr(policy, "predict", None)):
        raise TypeError("Factory must return reset(seed, instruction) + predict(observation)")
    if top_k_override is not None:
        if not hasattr(policy, "model") or not hasattr(policy.model, "top_k"):
            raise TypeError("Policy does not expose a sparse top_k setting")
        parsed = None if str(top_k_override).lower() == "all" else int(top_k_override)
        if parsed is not None and parsed <= 0:
            raise ValueError("--top-k-override must be positive or 'all'")
        policy.model.top_k = parsed
        manifest = dict(manifest)
        manifest["evaluation_override"] = {"top_k": parsed}
    return policy, manifest


def _to_rgb_uint8(raw):
    # Accept PIL images or arrays: float [0,1], 4D (first batch), gray, RGBA.
    from PIL import Image
    arr = np.asarray(raw.convert("RGB") if isinstance(raw, Image.Image) else raw)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    if arr.ndim != 3 or arr.shape[-1] < 3:
        raise ValueError(f"unsupported image shape {arr.shape}")
    arr = arr[..., :3]
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.size and float(arr.max()) <= 1.0:
            arr = arr * 255.0
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _preprocess_openvla_pil(raw, center_crop=True):
    # TensorFlow-free fallback: same flip, lanczos resize to 224 and 0.9-area
    # center crop as the official path, but no JPEG round trip, so it is not
    # bit-identical. Use for latency benchmarks, not for success-rate evals.
    from PIL import Image
    rgb = _to_rgb_uint8(raw)[::-1, ::-1]
    img = Image.fromarray(np.ascontiguousarray(rgb)).resize((224, 224), Image.LANCZOS)
    if center_crop:
        side = float(np.sqrt(.9))
        lo = int(round((1 - side) / 2 * 224))
        hi = int(round((1 + side) / 2 * 224))
        img = img.crop((lo, lo, hi, hi)).resize((224, 224), Image.BILINEAR)
    return img.convert("RGB")


def preprocess_openvla(raw_rgb, center_crop=True):
    # Match official libero_utils.resize_image + openvla_utils.crop_and_resize.
    try:
        import tensorflow as tf
    except ImportError:
        return _preprocess_openvla_pil(raw_rgb, center_crop)
    from PIL import Image
    rgb = np.ascontiguousarray(raw_rgb[::-1, ::-1])
    rgb = tf.io.decode_image(tf.image.encode_jpeg(rgb), expand_animations=False, dtype=tf.uint8)
    rgb = tf.image.resize(rgb, (224, 224), method="lanczos3", antialias=True)
    rgb = tf.cast(tf.clip_by_value(tf.round(rgb), 0, 255), tf.uint8)
    if center_crop:
        rgb = tf.image.convert_image_dtype(rgb, tf.float32)
        side = float(np.sqrt(.9))
        lo = (1 - side) / 2
        rgb = tf.image.crop_and_resize(rgb[None], [[lo, lo, lo + side, lo + side]], [0], (224, 224))[0]
        rgb = tf.image.convert_image_dtype(tf.clip_by_value(rgb, 0, 1), tf.uint8, saturate=True)
    return Image.fromarray(rgb.numpy()).convert("RGB")


class OpenVLA:
    def __init__(self, checkpoint, revision, device="cuda:0", attention="sdpa", suite="libero_spatial"):
        import torch
        from transformers import AutoModelForVision2Seq, AutoProcessor
        if not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Pin --revision to a full 40-character Hugging Face commit SHA")
        self.device = device
        self.processor = AutoProcessor.from_pretrained(checkpoint, revision=revision, trust_remote_code=True)
        self.model = AutoModelForVision2Seq.from_pretrained(
            checkpoint, revision=revision, trust_remote_code=True,
            torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
            attn_implementation=attention).to(device).eval()
        self.key = suite
        if self.key not in self.model.norm_stats:
            self.key += "_no_noops"
        if self.key not in self.model.norm_stats:
            raise ValueError(f"Checkpoint lacks {suite} action normalization statistics")

    def reset(self, seed, instruction):
        self.instruction = instruction

    def predict(self, observation):
        import torch
        image = preprocess_openvla(observation["agentview_image"])
        prompt = f"In: What action should the robot take to {self.instruction.lower()}?\nOut:"
        inputs = self.processor(prompt, image).to(self.device, dtype=torch.bfloat16)
        with torch.inference_mode():
            action = np.asarray(self.model.predict_action(**inputs, unnorm_key=self.key, do_sample=False)).copy()
        # Official LIBERO conversion: [0,1] open fraction -> [-1,+1], binarize, invert.
        action[-1] = -np.sign(2 * action[-1] - 1)
        return checked_action(action)
