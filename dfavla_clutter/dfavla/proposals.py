"""SAM proposal generation, deterministic crop construction, and caching."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from PIL import Image

from .models.mvsm import ProposalBatch
from .segmentation import proposals_from_masks


class ProposalBackend(Protocol):
    def generate(self, image_rgb: np.ndarray) -> list[dict]: ...


class SAMAutomaticProposalBackend:
    """Thin, explicit wrapper around MobileSAM or SAM ViT-H AMG."""

    def __init__(
        self,
        backend: str,
        checkpoint: str | Path,
        *,
        device: str = "cuda:0",
        points_per_side: int = 16,
        points_per_batch: int = 64,
    ) -> None:
        if backend not in {"mobile", "vit_h"}:
            raise ValueError("backend must be mobile or vit_h")
        if points_per_side <= 0 or points_per_batch <= 0:
            raise ValueError("SAM point settings must be positive")
        if backend == "mobile":
            from mobile_sam import SamAutomaticMaskGenerator, sam_model_registry

            registry_key = "vit_t"
        else:
            from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

            registry_key = "vit_h"
        self.backend = backend
        self.checkpoint = str(checkpoint)
        digest = hashlib.sha256()
        with Path(self.checkpoint).open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        checkpoint_sha256 = digest.hexdigest()
        model = sam_model_registry[registry_key](checkpoint=self.checkpoint).to(device).eval()
        self.generator = SamAutomaticMaskGenerator(
            model,
            points_per_side=points_per_side,
            points_per_batch=points_per_batch,
            crop_n_layers=0,
        )
        self.signature = (
            f"{backend}:checkpoint_sha256={checkpoint_sha256}:"
            f"pps={points_per_side}:ppb={points_per_batch}:crop=0"
        )

    @torch.inference_mode()
    def generate(self, image_rgb: np.ndarray) -> list[dict]:
        if image_rgb.dtype != np.uint8 or image_rgb.ndim != 3 or image_rgb.shape[-1] != 3:
            raise ValueError("SAM image must be uint8 RGB")
        return self.generator.generate(np.ascontiguousarray(image_rgb))


class CachedProposalBackend:
    """Content-addressed cache for deterministic SAM masks.

    The cache key includes both RGB bytes and the backend configuration.  Masks
    are bit-packed to keep an offline LIBERO preprocessing cache manageable.
    """

    def __init__(self, backend: ProposalBackend, cache_dir: str | Path, signature: str | None = None):
        self.backend = backend
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.signature = signature or getattr(backend, "signature", type(backend).__name__)

    def _key(self, image_rgb: np.ndarray) -> str:
        digest = hashlib.sha256()
        digest.update(self.signature.encode("utf-8"))
        digest.update(str(image_rgb.shape).encode("ascii"))
        digest.update(np.ascontiguousarray(image_rgb).tobytes())
        return digest.hexdigest()

    def generate(self, image_rgb: np.ndarray) -> list[dict]:
        key = self._key(image_rgb)
        path = self.cache_dir / key[:2] / f"{key}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                shape = tuple(int(x) for x in data["shape"])
                count = int(data["count"])
                packed = data["packed"]
                pixels = shape[0] * shape[1]
                masks = np.unpackbits(packed, axis=1, count=pixels).reshape(count, *shape).astype(bool)
                iou = data["iou"]
                stability = data["stability"]
            return [
                {
                    "segmentation": masks[index],
                    "predicted_iou": float(iou[index]),
                    "stability_score": float(stability[index]),
                }
                for index in range(count)
            ]

        records = self.backend.generate(image_rgb)
        masks = np.stack([np.asarray(record["segmentation"], dtype=bool) for record in records]) if records else np.zeros((0, *image_rgb.shape[:2]), dtype=bool)
        packed = np.packbits(masks.reshape(len(records), -1), axis=1)
        iou = np.asarray([record.get("predicted_iou", 0.0) for record in records], dtype=np.float32)
        stability = np.asarray([record.get("stability_score", 0.0) for record in records], dtype=np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                shape=np.asarray(image_rgb.shape[:2], dtype=np.int32),
                count=np.asarray(len(records), dtype=np.int32),
                packed=packed,
                iou=iou,
                stability=stability,
            )
        os.replace(temporary, path)
        return records


def masked_crops_from_records(
    image: Image.Image,
    records: list[dict],
    *,
    max_proposals: int = 16,
    background_rgb: tuple[int, int, int] = (127, 127, 127),
) -> tuple[list[Image.Image], ProposalBatch]:
    """Build masked crops in the same deterministic order as proposal boxes."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    proposals = proposals_from_masks(records, rgb.shape, max_proposals=max_proposals)
    crops: list[Image.Image] = []
    for mask_tensor in proposals.masks[0]:
        mask = mask_tensor.cpu().numpy().astype(bool)
        yy, xx = np.where(mask)
        if not len(xx):
            raise RuntimeError("Empty masks must have been removed before crop construction")
        x1, x2, y1, y2 = int(xx.min()), int(xx.max()), int(yy.min()), int(yy.max())
        canvas = np.empty_like(rgb)
        canvas[...] = np.asarray(background_rgb, dtype=np.uint8)
        canvas[mask] = rgb[mask]
        crops.append(Image.fromarray(canvas[y1 : y2 + 1, x1 : x2 + 1]).convert("RGB"))
    return crops, proposals


def prepare_sparse_pixels(
    image: Image.Image,
    image_processor,
    proposal_backend: ProposalBackend,
    *,
    max_proposals: int = 16,
) -> dict[str, torch.Tensor]:
    """Run SAM and the exact OpenVLA image transform for a single image."""
    image = image.convert("RGB")
    records = proposal_backend.generate(np.asarray(image, dtype=np.uint8))
    crops, proposals = masked_crops_from_records(image, records, max_proposals=max_proposals)
    pixel_values = image_processor(image, return_tensors="pt")["pixel_values"]
    if crops:
        crop_pixel_values = image_processor(crops, return_tensors="pt")["pixel_values"].unsqueeze(0)
    else:
        crop_pixel_values = pixel_values.new_empty((1, 0, *pixel_values.shape[1:]))
    return {
        "pixel_values": pixel_values,
        "crop_pixel_values": crop_pixel_values,
        "crop_boxes": proposals.boxes,
        "crop_valid": proposals.valid,
    }
