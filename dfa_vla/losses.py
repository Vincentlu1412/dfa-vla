"""Objectives: L_total = L_action + w_align * L_align + w_gate * L_gate.

Both auxiliary losses use one annotation: which of the k proposals is the task
target. See docs/method.md §5 for how to recover it from LIBERO's BDDL goal
predicate plus a robosuite instance-segmentation render.

Note what is *absent*: an L_mask-style sparsity term and its rho
hyperparameter. That penalty existed only to stop the gate collapsing to zero,
and the collapse was possible only because the gate had no supervision. Once
the gate is trained against the target indicator, the degenerate solution is
gone and so is the need for a hyperparameter nobody could report a value for.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def action_l1(pred: torch.Tensor, target: torch.Tensor,
              weights: torch.Tensor | None = None) -> torch.Tensor:
    """L1 over the 7-DoF action.

    OpenVLA regresses DISCRETE action tokens with cross-entropy. Switching to
    continuous L1 is a real architectural change that can move LIBERO success
    by more than the effect being measured, which is why ablation row A1
    (OpenVLA + continuous head, nothing else) is not optional.

    ``weights`` lets you down-weight the binary gripper dimension, which is
    otherwise dominated by the 6 continuous dims.
    """
    err = (pred - target).abs()
    if weights is not None:
        err = err * weights
    return err.mean()


def align_infonce(
    query: torch.Tensor,          # (B, d_t) pooled instruction query
    v_local: torch.Tensor,        # (B, k, d_t) projected proposal features
    target_idx: torch.Tensor,     # (B,) index of the target proposal, -1 = none
    valid: torch.Tensor,          # (B, k) bool
    scorer: nn.Module | None = None,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Shapes the space the selector ranks in.

    Negatives are the *other proposals in the same image*. Those are the hard
    negatives that teach the selector to discriminate inside a cluttered scene,
    which is exactly the capability the paper claims. In-batch negatives from
    other images are easy and add little; they are omitted deliberately.

    Samples with ``target_idx < 0`` (no proposal matched the ground-truth mask)
    are skipped rather than trained on a wrong positive.
    """
    keep = target_idx >= 0
    if not keep.any():
        return v_local.new_zeros(())

    q, v = query[keep], v_local[keep]
    tgt, val = target_idx[keep], valid[keep]

    if scorer is not None:
        logits = scorer(v, q) / temperature
    else:
        logits = F.cosine_similarity(v, q.unsqueeze(1), dim=-1) / temperature

    logits = logits.masked_fill(~val, float("-inf"))
    return F.cross_entropy(logits, tgt)


def gate_bce(
    gate: torch.Tensor,           # (B, k) in (0, 1)
    target_idx: torch.Tensor,     # (B,)
    valid: torch.Tensor,          # (B, k) bool
    pos_weight: float | None = None,
) -> torch.Tensor:
    """Gives the gate an explicit, checkable job: 'is this proposal the target?'

    Because this is supervised, the gate can be evaluated on its own -- report
    AUC and precision@M over the proposal set. That is a far stronger claim
    than "we added a learnable scalar and success went up 0.4 points", and it
    is a claim a reviewer can verify.

    With one positive among k~32 proposals, set pos_weight ~ k-1 or the loss is
    dominated by negatives and the gate saturates near 0.
    """
    keep = target_idx >= 0
    if not keep.any():
        return gate.new_zeros(())

    g, tgt, val = gate[keep], target_idx[keep], valid[keep]
    labels = torch.zeros_like(g).scatter_(1, tgt.unsqueeze(1), 1.0)

    eps = 1e-6
    g = g.clamp(eps, 1 - eps)
    pw = g.new_tensor(pos_weight if pos_weight is not None
                      else max(1.0, g.shape[1] - 1))
    loss = -(pw * labels * g.log() + (1 - labels) * (1 - g).log())
    return (loss * val).sum() / val.sum().clamp(min=1)


@torch.no_grad()
def gate_metrics(gate: torch.Tensor, target_idx: torch.Tensor,
                 valid: torch.Tensor, m: int = 4) -> dict[str, torch.Tensor]:
    """precision@M and mean target rank -- report these in the paper."""
    keep = target_idx >= 0
    if not keep.any():
        return {}
    g = gate[keep].masked_fill(~valid[keep], -1.0)
    tgt = target_idx[keep]

    topm = g.topk(min(m, g.shape[1]), dim=-1).indices
    hit = (topm == tgt.unsqueeze(1)).any(dim=1).float()

    order = g.argsort(dim=-1, descending=True)
    rank = (order == tgt.unsqueeze(1)).float().argmax(dim=1).float()

    return {"gate/precision_at_m": hit.mean(), "gate/target_rank": rank.mean()}


class DFAVLALoss(nn.Module):
    def __init__(self, w_align: float = 0.5, w_gate: float = 0.5,
                 temperature: float = 0.07) -> None:
        super().__init__()
        self.w_align, self.w_gate, self.temperature = w_align, w_gate, temperature

    def forward(self, *, pred_action, target_action, query, v_local,
                gate, target_idx, proposal_valid, scorer=None,
                action_weights=None, m=4):
        l_action = action_l1(pred_action, target_action, action_weights)
        l_align = align_infonce(query, v_local, target_idx, proposal_valid,
                                scorer, self.temperature)
        l_gate = gate_bce(gate, target_idx, proposal_valid)
        total = l_action + self.w_align * l_align + self.w_gate * l_gate

        logs = {
            "loss/total": total.detach(),
            "loss/action": l_action.detach(),
            "loss/align": l_align.detach(),
            "loss/gate": l_gate.detach(),
        }
        logs.update(gate_metrics(gate, target_idx, proposal_valid, m))
        return total, logs
