"""Within-scene, multi-positive alignment for the v10 method.

Only training annotations may determine positives. SAM masks alone are not
task labels. No-positive scenes are skipped and their count must be logged.
"""
import torch
from torch import nn
import torch.nn.functional as F


def region_alignment(local_tokens, text_context, positive_mask, valid_mask=None, temperature=.07):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if local_tokens.ndim != 3 or text_context.shape != (local_tokens.shape[0], local_tokens.shape[2]):
        raise ValueError("Expected local [B,M,D] and text [B,D]")
    if positive_mask.shape != local_tokens.shape[:2]:
        raise ValueError("positive_mask must be [B,M]")
    valid = torch.ones_like(positive_mask, dtype=torch.bool) if valid_mask is None else valid_mask.bool()
    if valid.shape != positive_mask.shape:
        raise ValueError("valid_mask must be [B,M]")
    positive = positive_mask.bool()
    if (positive & ~valid).any():
        raise ValueError("A padded proposal cannot be a positive")
    usable = positive.any(-1) & valid.any(-1)
    skipped = int((~usable).sum().item())
    if not usable.any():
        return local_tokens.sum() * 0, skipped
    logits = torch.einsum('bmd,bd->bm', F.normalize(local_tokens.float(), dim=-1),
                          F.normalize(text_context.float(), dim=-1)) / temperature
    logits, positive, valid = logits[usable], positive[usable], valid[usable]
    numerator = torch.logsumexp(logits.masked_fill(~positive, -torch.inf), -1)
    denominator = torch.logsumexp(logits.masked_fill(~valid, -torch.inf), -1)
    return (denominator - numerator).mean(), skipped


def action_head(dim=4096):
    return nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Linear(256, 7), nn.Tanh())


def v10_loss(output, target_actions, positive_mask, *, rho, lambda_align=.5, lambda_gate=.5, temperature=.07):
    if target_actions.shape != output.actions.shape or not torch.isfinite(target_actions).all():
        raise ValueError("Invalid target actions")
    if target_actions.abs().max() > 1.00001:
        raise ValueError("Training actions must use documented normalized [-1,1] units")
    if min(lambda_align, lambda_gate) < 0:
        raise ValueError("Negative loss weight")
    from .dfaf import DFAF
    n_global = output.mvsm.global_tokens.shape[1]
    if lambda_align and positive_mask is None:
        raise ValueError("Alignment requires TRAINING target annotations; never use evaluation labels")
    if lambda_align:
        alignment, skipped = region_alignment(output.mvsm.projected_tokens[:, n_global:],
            output.dfaf.text_context, positive_mask, temperature=temperature)
    else:
        alignment, skipped = output.actions.sum() * 0, 0
    action = F.l1_loss(output.actions, target_actions)
    gate = DFAF.target_rate_loss(output.dfaf.gates, rho)
    return {'total': action + lambda_align * alignment + lambda_gate * gate,
            'action': action, 'alignment': alignment, 'gate': gate, 'skipped_alignment': skipped}
