"""Multi-scale Visual-Semantic Modeling (MVSM).

Global DINOv2 grid features + SAM-proposal crops re-encoded by the *same* frozen
DINOv2 encoder, projected into the LLM embedding space and returned as two
separate streams.

Design notes that matter for the paper's claims
-----------------------------------------------
* Crops are re-encoded, NOT RoIAlign'd off the global map. The whole point of
  the section is that a 14x14 global grid cannot recover detail already
  destroyed by patch quantization. Ablate against ``RoIAlignMVSM`` or the claim
  is unsupported.
* All k crops go through DINOv2 in ONE batched forward. Looping makes latency
  scale with k, which at k=32 is the difference between a usable control loop
  and an unusable one.
* Masked-out pixels are set to the *normalization mean* (i.e. 0 after
  normalization), not to black. Black is a strong out-of-distribution signal
  for a ViT trained on natural images and will bias the local features.
* k is deliberately large (32 by default, from SAM's automatic mask
  generation). Selection is only meaningful when there is something to select
  from: picking 5 of 8 proposals is not a mechanism, picking 4 of 32 is.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MVSMOutput:
    """Global and local streams are kept SEPARATE on purpose.

    DFAF selects among proposals only; the global grid is never filtered.
    Merging them into one pool destroys the spatial
    grounding that continuous action regression depends on, and also makes the
    ranking meaningless: individual patch embeddings and mean-pooled crop
    embeddings have different norms and statistics, so one cosine ranking over
    their union systematically favours one population irrespective of task
    relevance.
    """

    v_global: torch.Tensor         # (B, 196, d_t) projected global grid
    v_local: torch.Tensor          # (B, k_max, d_t) projected proposal features
    proposal_valid: torch.Tensor   # (B, k_max) bool; False on padded slots
    v_local_raw: torch.Tensor      # (B, k_max, d_v) pre-projection


class MVSM(nn.Module):
    """Global + segment-guided local visual tokens.

    Parameters
    ----------
    dino : nn.Module
        Frozen DINOv2. Must expose ``forward_features`` returning patch tokens
        of shape (B, N, d_v), or be wrapped so that ``dino(x) -> (B, N, d_v)``.
    d_v : int
        DINOv2 feature dim (1024 for ViT-L/14).
    d_t : int
        LLM embedding dim (4096 for Llama-2-7B).
    k_max : int
        Fixed number of local crop slots. Fixed so that batching works; scenes
        with fewer proposals are padded and masked out via ``valid``.
    crop_size : int
        Crops are resized to this before re-encoding. Keep equal to the encoder's
        native resolution (224) -- that is where the effective-resolution gain
        comes from.
    """

    def __init__(
        self,
        dino: nn.Module,
        d_v: int = 1024,
        d_t: int = 4096,
        k_max: int = 32,
        crop_size: int = 224,
        pixel_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        pixel_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        super().__init__()
        self.dino = dino
        for p in self.dino.parameters():
            p.requires_grad_(False)

        self.d_v, self.d_t = d_v, d_t
        self.k_max, self.crop_size = k_max, crop_size

        # Single shared projection for global and local tokens. Using two
        # separate projections is a reasonable variant but then the ablation
        # "does the gain come from MVSM or from extra projection capacity?"
        # needs its own row.
        self.w_proj = nn.Linear(d_v, d_t)

        self.register_buffer("pixel_mean", torch.tensor(pixel_mean).view(1, 3, 1, 1))
        self.register_buffer("pixel_std", torch.tensor(pixel_std).view(1, 3, 1, 1))

    # ------------------------------------------------------------------ utils

    def _normalize(self, img: torch.Tensor) -> torch.Tensor:
        return (img - self.pixel_mean) / self.pixel_std

    def _extract_crops(
        self,
        img: torch.Tensor,            # (B, 3, H, W) in [0, 1], UNnormalized
        boxes: torch.Tensor,          # (B, k_max, 4) xyxy in pixels
        masks: torch.Tensor | None,   # (B, k_max, H, W) float in {0,1} or None
        valid: torch.Tensor,          # (B, k_max) bool
    ) -> torch.Tensor:
        """Return (B * k_max, 3, crop, crop) normalized crops."""
        B, _, H, W = img.shape
        k = self.k_max
        out = img.new_zeros(B * k, 3, self.crop_size, self.crop_size)

        for b in range(B):
            for i in range(k):
                if not valid[b, i]:
                    continue  # stays at 0 == normalization mean after _normalize
                x0, y0, x1, y1 = boxes[b, i].round().long().tolist()
                x0, y0 = max(0, x0), max(0, y0)
                x1, y1 = min(W, max(x1, x0 + 1)), min(H, max(y1, y0 + 1))

                patch = img[b : b + 1, :, y0:y1, x0:x1]
                if masks is not None:
                    m = masks[b : b + 1, i : i + 1, y0:y1, x0:x1]
                    # Suppress non-object pixels toward the dataset mean rather
                    # than toward black -- see module docstring.
                    mean = self.pixel_mean.to(patch.dtype)
                    patch = patch * m + mean * (1.0 - m)

                out[b * k + i] = F.interpolate(
                    patch,
                    size=(self.crop_size, self.crop_size),
                    mode="bilinear",
                    align_corners=False,
                )[0]

        return self._normalize(out)

    # ---------------------------------------------------------------- forward

    @torch.no_grad()
    def _encode_frozen(self, x: torch.Tensor) -> torch.Tensor:
        """DINOv2 is frozen; no graph needed through it."""
        feats = self.dino(x)
        if isinstance(feats, dict):                     # timm / hub variants
            feats = feats.get("x_norm_patchtokens", feats.get("last_hidden_state"))
        return feats                                     # (B, N, d_v)

    def forward(
        self,
        img: torch.Tensor,                  # (B, 3, H, W) in [0, 1]
        boxes: torch.Tensor,                # (B, k_max, 4) xyxy
        valid: torch.Tensor,                # (B, k_max) bool
        masks: torch.Tensor | None = None,  # (B, k_max, H, W)
    ) -> MVSMOutput:
        B = img.shape[0]

        # --- global branch -------------------------------------------------
        g = self._encode_frozen(self._normalize(img))    # (B, 196, d_v)

        # --- local branch: ONE batched forward over all B*k crops ----------
        crops = self._extract_crops(img, boxes, masks, valid)
        l = self._encode_frozen(crops)                   # (B*k, N, d_v)
        l = l.mean(dim=1).view(B, self.k_max, self.d_v)  # pooled -> (B, k, d_v)

        # Project both streams with the same matrix (shared, so the two
        # populations land in one space) but return them separately.
        v_global = self.w_proj(g)                        # (B, 196, d_t)
        v_local = self.w_proj(l)                         # (B, k,   d_t)

        # Zero padded slots so they cannot leak into pooling or scoring.
        v_local = v_local * valid.unsqueeze(-1).to(v_local.dtype)

        return MVSMOutput(v_global=v_global, v_local=v_local,
                          proposal_valid=valid, v_local_raw=l)


class RoIAlignMVSM(nn.Module):
    """Ablation arm: pool local features off the global map instead of
    re-encoding crops, so the crop-re-encoding argument is testable.

    If this matches full MVSM, the crop re-encoding (and most of the added
    latency) is not earning its place -- report that.
    """

    def __init__(self, dino: nn.Module, d_v: int = 1024, d_t: int = 4096,
                 k_max: int = 32, grid: int = 14, out_size: int = 3) -> None:
        super().__init__()
        from torchvision.ops import roi_align  # noqa: F401  (import-time check)

        self.dino, self.grid, self.out_size = dino, grid, out_size
        self.k_max, self.d_v = k_max, d_v
        for p in self.dino.parameters():
            p.requires_grad_(False)
        self.w_proj = nn.Linear(d_v, d_t)

    def forward(self, img, boxes, valid, masks=None):  # noqa: ANN001
        from torchvision.ops import roi_align

        B, _, H, W = img.shape
        with torch.no_grad():
            g = self.dino(img)
            if isinstance(g, dict):
                g = g.get("x_norm_patchtokens", g.get("last_hidden_state"))
        fmap = g.transpose(1, 2).reshape(B, self.d_v, self.grid, self.grid)

        rois = [boxes[b][valid[b]] for b in range(B)]
        scale = self.grid / H
        pooled = roi_align(fmap, rois, output_size=self.out_size,
                           spatial_scale=scale, aligned=True)
        pooled = pooled.mean(dim=(2, 3))                # (sum_valid, d_v)

        local = fmap.new_zeros(B, self.k_max, self.d_v)
        cur = 0
        for b in range(B):
            n = int(valid[b].sum())
            local[b, :n] = pooled[cur : cur + n]
            cur += n

        v_local = self.w_proj(local) * valid.unsqueeze(-1).to(local.dtype)
        return MVSMOutput(v_global=self.w_proj(g), v_local=v_local,
                          proposal_valid=valid, v_local_raw=local)
