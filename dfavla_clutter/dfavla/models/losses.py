"""LEGACY v7 in-batch objective retained for regression testing only.

This is NOT the v9/v10 within-scene region objective. New training uses
region_loss.v10_loss. It is not exported as the public dfavla_loss API.
"""

from dataclasses import dataclass

import torch
from torch import Tensor
import torch.nn.functional as F

from .dfaf import DFAF


def action_l1_loss(predicted: Tensor, target: Tensor) -> Tensor:
    """Mean absolute error for a continuous action vector."""
    if predicted.shape != target.shape:
        raise ValueError("predicted and target actions must have the same shape")
    return F.l1_loss(predicted, target)


def in_batch_alignment_loss(visual: Tensor, text: Tensor, temperature: float = 0.07) -> Tensor:
    """Symmetric in-batch InfoNCE over paired visual/instruction features."""
    if visual.ndim != 2 or text.ndim != 2 or visual.shape != text.shape:
        raise ValueError("visual and text must share shape [batch, dim]")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    visual = F.normalize(visual, dim=-1, eps=1e-6)
    text = F.normalize(text, dim=-1, eps=1e-6)
    logits = visual @ text.transpose(0, 1) / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (
        F.cross_entropy(logits, labels)
        + F.cross_entropy(logits.transpose(0, 1), labels)
    )


@dataclass
class LossBreakdown:
    total: Tensor
    action: Tensor
    alignment: Tensor
    target_rate: Tensor


def dfavla_loss(
    predicted_actions: Tensor,
    target_actions: Tensor,
    visual_context: Tensor,
    text_context: Tensor,
    gates: Tensor,
    *,
    rho: float,
    alignment_weight: float = 0.1,
    target_rate_weight: float = 0.01,
    temperature: float = 0.07,
) -> LossBreakdown:
    """Combine action, alignment and target-rate terms with explicit weights."""
    if alignment_weight < 0 or target_rate_weight < 0:
        raise ValueError("loss weights must be non-negative")
    action = action_l1_loss(predicted_actions, target_actions)
    alignment = in_batch_alignment_loss(visual_context, text_context, temperature)
    target_rate = DFAF.target_rate_loss(gates, rho)
    total = action + alignment_weight * alignment + target_rate_weight * target_rate
    return LossBreakdown(total=total, action=action, alignment=alignment, target_rate=target_rate)
