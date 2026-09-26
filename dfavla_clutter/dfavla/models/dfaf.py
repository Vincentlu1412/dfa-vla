"""Dynamic Fine-grained Alignment and Fusion (DFAF).

The full text-token sequence is never pooled away. Mean pooling is used only
to obtain a sentence context for visual-token scoring and content gates. The
output prefix is [F; H_text], matching Figure 2 and the clarified model design.
"""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
import torch.nn.functional as F


ScoreMode = Literal["cosine", "abs_cosine"]


@dataclass
class DFAFOutput:
    prompt_embeddings: Tensor
    prompt_attention_mask: Tensor
    fused_visual_tokens: Tensor
    selected_visual_tokens: Tensor
    selected_indices: Tensor
    selected_scores: Tensor
    all_scores: Tensor
    gates: Tensor
    text_context: Tensor


def masked_mean(tokens: Tensor, mask: Tensor) -> Tensor:
    if tokens.ndim != 3:
        raise ValueError("text_tokens must have shape [batch, length, dim]")
    if mask.shape != tokens.shape[:2]:
        raise ValueError("text_attention_mask must have shape [batch, length]")
    weight = mask.to(dtype=tokens.dtype).unsqueeze(-1)
    count = weight.sum(dim=1)
    if torch.any(count == 0):
        raise ValueError("Every sample must contain at least one text token")
    return (tokens * weight).sum(dim=1) / count


class DFAF(nn.Module):
    """Parameter-free hard Top-K ranking followed by a learned scalar gate.

    Args:
        dim: shared visual/text embedding dimension.
        top_k: number of visual tokens retained before the language model.
        score_mode: ``abs_cosine`` reproduces the v9 absolute-cosine formula.
            ``cosine`` is available for the recommended ablation because
            absolute cosine can rank strong negative alignment as relevant.

    Hard Top-K indices are discrete. Gradients flow through selected visual
    values and the learned gate, not through the index decision. This module
    does not claim a straight-through estimator that is absent from the manuscript.
    """

    def __init__(self, dim: int, top_k: int | None = 5, score_mode: ScoreMode = "cosine", gate_mode: str = "learned"):
        super().__init__()
        if dim <= 0 or (top_k is not None and top_k <= 0):
            raise ValueError("dim and top_k must be positive")
        if score_mode not in ("cosine", "abs_cosine"):
            raise ValueError(f"Unsupported score_mode: {score_mode}")
        self.dim = dim
        self.top_k = top_k
        self.score_mode = score_mode
        if gate_mode not in ('learned', 'ones'):
            raise ValueError("gate_mode must be learned or ones")
        self.gate_mode = gate_mode
        # Eq. 13: one scalar logit from each selected token and one from T_mean.
        self.visual_gate = nn.Linear(dim, 1, bias=False)
        self.text_gate = nn.Linear(dim, 1, bias=False)
        if gate_mode == 'ones':
            self.visual_gate.requires_grad_(False)
            self.text_gate.requires_grad_(False)

    def score(self, visual_tokens: Tensor, text_context: Tensor) -> Tensor:
        visual_unit = F.normalize(visual_tokens, p=2, dim=-1, eps=1e-6)
        text_unit = F.normalize(text_context, p=2, dim=-1, eps=1e-6)
        scores = torch.einsum("bnd,bd->bn", visual_unit, text_unit)
        return scores.abs() if self.score_mode == "abs_cosine" else scores

    def forward(
        self,
        visual_tokens: Tensor,
        text_tokens: Tensor,
        text_attention_mask: Tensor | None = None,
    ) -> DFAFOutput:
        if visual_tokens.ndim != 3 or visual_tokens.shape[-1] != self.dim:
            raise ValueError(f"visual_tokens must have shape [batch, N, {self.dim}]")
        if text_tokens.ndim != 3 or text_tokens.shape[-1] != self.dim:
            raise ValueError(f"text_tokens must have shape [batch, L, {self.dim}]")
        if visual_tokens.shape[0] != text_tokens.shape[0]:
            raise ValueError("Visual and text batch sizes differ")
        k = visual_tokens.shape[1] if self.top_k is None else self.top_k
        if visual_tokens.shape[1] < k:
            raise ValueError(f"Need at least K={self.top_k} visual tokens")
        if text_attention_mask is None:
            text_attention_mask = torch.ones(
                text_tokens.shape[:2], dtype=torch.bool, device=text_tokens.device
            )

        text_context = masked_mean(text_tokens, text_attention_mask)
        scores = self.score(visual_tokens, text_context)
        if self.top_k is None:
            selected_indices = torch.arange(k, device=scores.device).expand(scores.shape[0], -1)
        else:
            # Rank by relevance, then keep the original spatial/proposal order.
            # A tiny score change must not arbitrarily reorder all LLM positions.
            selected_indices = torch.topk(scores, k=k, dim=1).indices.sort(dim=1).values
        selected_scores = scores.gather(1, selected_indices)
        gather_index = selected_indices.unsqueeze(-1).expand(-1, -1, self.dim)
        selected = visual_tokens.gather(dim=1, index=gather_index)

        gate_logits = self.visual_gate(selected) + self.text_gate(text_context).unsqueeze(1)
        gates = torch.sigmoid(gate_logits) if self.gate_mode == 'learned' else torch.ones_like(gate_logits)
        fused = gates * selected

        # Visual prefix first; all original, unpooled text tokens follow.
        prompt_embeddings = torch.cat((fused, text_tokens), dim=1)
        visual_mask = torch.ones(
            (text_tokens.shape[0], k),
            dtype=text_attention_mask.dtype,
            device=text_attention_mask.device,
        )
        prompt_attention_mask = torch.cat((visual_mask, text_attention_mask), dim=1)
        return DFAFOutput(
            prompt_embeddings=prompt_embeddings,
            prompt_attention_mask=prompt_attention_mask,
            fused_visual_tokens=fused,
            selected_visual_tokens=selected,
            selected_indices=selected_indices,
            selected_scores=selected_scores,
            all_scores=scores,
            gates=gates,
            text_context=text_context,
        )

    @staticmethod
    def target_rate_loss(gates: Tensor, rho: float) -> Tensor:
        """Eq. 20: |mean(alpha) - rho|, averaged across the batch."""
        if not 0.0 <= rho <= 1.0:
            raise ValueError("rho must lie in [0, 1]")
        if gates.ndim != 3 or gates.shape[-1] != 1:
            raise ValueError("gates must have shape [batch, K, 1]")
        return (gates.mean(dim=1).squeeze(-1) - rho).abs().mean()
