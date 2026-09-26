"""Multi-scale Visual-Semantic Modeling (MVSM) reference implementation.

The module accepts proposal boxes and masks from a frozen segmentation model,
re-encodes masked image crops with the same vision encoder used for the global
image, pools each crop to one local token, then projects [V_global; V_local].
"""

from dataclasses import dataclass
from typing import Any, Callable

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass
class ProposalBatch:
    boxes: Tensor
    masks: Tensor
    valid: Tensor


@dataclass
class MVSMOutput:
    projected_tokens: Tensor
    global_tokens: Tensor
    local_tokens: Tensor
    masked_crops: Tensor


def _patch_tokens(output: Any) -> Tensor:
    """Accept a tensor or common Hugging Face / timm encoder outputs."""
    if isinstance(output, Tensor):
        tokens = output
    elif hasattr(output, "last_hidden_state"):
        tokens = output.last_hidden_state
    elif isinstance(output, dict) and "last_hidden_state" in output:
        tokens = output["last_hidden_state"]
    elif isinstance(output, dict) and "x_norm_patchtokens" in output:
        tokens = output["x_norm_patchtokens"]
    else:
        raise TypeError("Vision encoder must return patch tokens or last_hidden_state")
    if tokens.ndim != 3:
        raise ValueError("Vision encoder output must have shape [batch, tokens, dim]")
    return tokens


def _normalized_box_grid(boxes: Tensor, size: int) -> Tensor:
    """Create crop grids for boxes in normalized image coordinates [0, 1]."""
    if boxes.ndim != 2 or boxes.shape[-1] != 4:
        raise ValueError("boxes must have shape [M, 4]")
    if torch.any(boxes < 0) or torch.any(boxes > 1):
        raise ValueError("box coordinates must lie in [0, 1]")
    x1, y1, x2, y2 = boxes.unbind(dim=-1)
    if torch.any(x2 <= x1) or torch.any(y2 <= y1):
        raise ValueError("Each box must satisfy x2>x1 and y2>y1")
    axis = torch.linspace(0, 1, size, device=boxes.device, dtype=boxes.dtype)
    gy, gx = torch.meshgrid(axis, axis, indexing="ij")
    gx = gx.unsqueeze(0) * (x2 - x1)[:, None, None] + x1[:, None, None]
    gy = gy.unsqueeze(0) * (y2 - y1)[:, None, None] + y1[:, None, None]
    return torch.stack((gx * 2 - 1, gy * 2 - 1), dim=-1)


class MVSM(nn.Module):
    """Re-encode segment-guided crops and build the visual token sequence.

    ``vision_encoder`` is shared for full images and crops. ``encoder_call`` can
    adapt preprocessing or a particular DINOv2 API; by default it calls the
    module directly. Set ``drop_prefix_tokens`` to 1 only when the selected
    encoder output actually contains a CLS token. For Hugging Face DINOv2,
    inspect the chosen model output and record the exact revision.
    """

    def __init__(
        self,
        vision_encoder: nn.Module,
        vision_dim: int,
        text_dim: int,
        crop_size: int = 224,
        drop_prefix_tokens: int = 0,
        encoder_call: Callable[[nn.Module, Tensor], Any] | None = None,
        use_position: bool = True,
    ):
        super().__init__()
        if vision_dim <= 0 or text_dim <= 0 or crop_size <= 0:
            raise ValueError("Dimensions and crop_size must be positive")
        self.vision_encoder = vision_encoder
        self.crop_size = crop_size
        self.drop_prefix_tokens = drop_prefix_tokens
        self.encoder_call = encoder_call or (lambda encoder, pixels: encoder(pixels))
        self.projection = nn.Linear(vision_dim, text_dim)
        self.position_projection = nn.Linear(4, text_dim, bias=False) if use_position else None
        if self.position_projection is not None:
            nn.init.zeros_(self.position_projection.weight)

    def encode(self, pixels: Tensor) -> Tensor:
        tokens = _patch_tokens(self.encoder_call(self.vision_encoder, pixels))
        if self.drop_prefix_tokens:
            if tokens.shape[1] <= self.drop_prefix_tokens:
                raise ValueError("drop_prefix_tokens removes every encoder token")
            tokens = tokens[:, self.drop_prefix_tokens :]
        return tokens

    def make_masked_crops(self, images: Tensor, proposals: ProposalBatch) -> Tensor:
        if images.ndim != 4:
            raise ValueError("images must have shape [batch, channels, height, width]")
        batch, _, height, width = images.shape
        boxes, masks, valid = proposals.boxes, proposals.masks, proposals.valid
        if boxes.ndim != 3 or boxes.shape[0] != batch or boxes.shape[-1] != 4:
            raise ValueError("boxes must have shape [batch, K, 4]")
        if masks.shape != (batch, boxes.shape[1], height, width):
            raise ValueError("masks must have shape [batch, K, image_height, image_width]")
        if valid.shape != boxes.shape[:2] or not torch.all(valid):
            raise ValueError("This reference path requires exactly M valid proposals per sample")
        k = boxes.shape[1]
        flat_boxes = boxes.reshape(batch * k, 4)
        grid = _normalized_box_grid(flat_boxes, self.crop_size)
        repeated = images[:, None].expand(-1, k, -1, -1, -1).reshape(
            batch * k, images.shape[1], height, width
        )
        flat_masks = masks.reshape(batch * k, 1, height, width).to(images.dtype)
        crop = F.grid_sample(repeated, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        mask = F.grid_sample(flat_masks, grid, mode="nearest", padding_mode="zeros", align_corners=True)
        return crop * mask

    def forward(self, images: Tensor, proposals: ProposalBatch) -> MVSMOutput:
        global_tokens = self.encode(images)
        batch, k = proposals.boxes.shape[:2]
        if k:
            crops = self.make_masked_crops(images, proposals)
            crop_patch_tokens = self.encode(crops)
            local_tokens = crop_patch_tokens.mean(dim=1).reshape(batch, k, -1)
        else:
            crops = images.new_empty((0, images.shape[1], self.crop_size, self.crop_size))
            local_tokens = global_tokens.new_empty((batch, 0, global_tokens.shape[-1]))
        visual_tokens = torch.cat((global_tokens, local_tokens), dim=1)
        projected = self.projection(visual_tokens)
        if self.position_projection is not None:
            side = int(global_tokens.shape[1] ** .5)
            if side * side != global_tokens.shape[1]:
                raise ValueError("Position encoding needs a square patch grid without CLS/register tokens")
            axis = torch.arange(side, device=images.device, dtype=images.dtype) / side
            yy, xx = torch.meshgrid(axis, axis, indexing="ij")
            global_boxes = torch.stack((xx, yy, xx + 1/side, yy + 1/side), -1).reshape(1, -1, 4).expand(batch, -1, -1)
            boxes = torch.cat((global_boxes, proposals.boxes.to(images.dtype)), 1)
            projected = projected + self.position_projection(boxes.to(projected.dtype))
        return MVSMOutput(
            projected_tokens=projected,
            global_tokens=global_tokens,
            local_tokens=local_tokens,
            masked_crops=crops.reshape(batch, k, *crops.shape[1:]),
        )
