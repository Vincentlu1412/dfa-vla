"""Dynamic Fine-grained Alignment and Fusion (DFAF).

Instruction-conditioned selection over *object proposals*. The global DINOv2
grid is never filtered -- it carries the spatial grounding that continuous
action regression depends on. DFAF decides which of the k segmentation
proposals are worth adding on top of it.

    [ V_global (196) ; F (M selected proposals) ; H_text ]  ->  Llama-2-7B

Design rationale for each choice is in docs/method.md.
Short version: filtering the global grid down to a handful of patches destroys
the very spatial detail the perception module exists to supply, and ranking
global patch tokens against mean-pooled crop tokens in one pool compares two
populations with different statistics.

Components
----------
TextQueryPool   learned attention pooling over instruction tokens -> q
BilinearScorer  low-rank bilinear score s_i = <W_v v_i, W_q q> / sqrt(d_s)
DFAF            soft-weight (train) / hard top-M (eval) + score-derived gate
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DFAFOutput:
    fused: torch.Tensor        # (B, M, d_t) gated proposal tokens
    indices: torch.Tensor      # (B, M) selected proposal indices (-1 = padding)
    scores: torch.Tensor       # (B, k) raw proposal scores (for L_align / AUC)
    gate: torch.Tensor         # (B, k) sigmoid(s/tau), the target-confidence head
    query: torch.Tensor        # (B, d_t) pooled instruction query
    soft: bool                 # True if soft-weighted (training) path was used


class TextQueryPool(nn.Module):
    """Attention pooling over instruction tokens.

    Replaces ``T_mean = Mean(H_text)``. A mean over "pick up the light bulb and
    place it on the brown plate" averages verbs, articles and *two different
    objects* into one direction that points at neither. Compensating for that
    with |cosine| only makes it worse: it scores a maximally anti-correlated
    proposal as highly as a maximally correlated one. Both problems disappear
    once the query is learned.
    """

    def __init__(self, d_t: int = 4096, d_hidden: int = 256) -> None:
        super().__init__()
        self.proj = nn.Linear(d_t, d_hidden)
        self.score = nn.Linear(d_hidden, 1, bias=False)

    def forward(self, h_text: torch.Tensor,
                text_mask: torch.Tensor | None = None) -> torch.Tensor:
        a = self.score(torch.tanh(self.proj(h_text))).squeeze(-1)   # (B, L)
        if text_mask is not None:
            a = a.masked_fill(~text_mask, float("-inf"))
        a = a.softmax(dim=-1)
        return torch.einsum("bl,bld->bd", a, h_text)                # (B, d_t)


class BilinearScorer(nn.Module):
    """s_i = <W_v v_i, W_q q> / sqrt(d_s).

    ~2M params at d_t=4096, d_s=256. A parameter-free cosine selector is
    cheaper, but that is a weakness rather than a feature: nothing in it was
    ever trained to represent task relevance. These two projections are exactly
    what L_align shapes.
    """

    def __init__(self, d_t: int = 4096, d_s: int = 256) -> None:
        super().__init__()
        self.w_v = nn.Linear(d_t, d_s, bias=False)
        self.w_q = nn.Linear(d_t, d_s, bias=False)
        self.d_s = d_s

    def forward(self, v: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        zv = self.w_v(v)                                   # (B, k, d_s)
        zq = self.w_q(q)                                   # (B, d_s)
        return torch.einsum("bkd,bd->bk", zv, zq) / (self.d_s ** 0.5)


class CosineScorer(nn.Module):
    """Ablation A7: the original parameter-free cosine, kept for comparison."""

    def __init__(self, use_abs: bool = True) -> None:
        super().__init__()
        self.use_abs = use_abs

    def forward(self, v: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        s = F.cosine_similarity(v, q.unsqueeze(1), dim=-1)
        return s.abs() if self.use_abs else s


class DFAF(nn.Module):
    """Parameters
    ----------
    m : int
        Number of proposals kept at inference. With k~32 SAM proposals and M~4,
        top-M does real work. At k~8, "pick 5 of 8" would not.
    tau_start, tau_end : float
        Softmax temperature schedule. Training soft-weights all k proposals;
        as tau anneals the soft path converges to the hard top-M used at eval,
        so the train/test gap closes without straight-through's gradient bias.
    gate_tau : float
        Temperature of the score->gate sigmoid.
    """

    def __init__(
        self,
        d_t: int = 4096,
        m: int = 4,
        d_s: int = 256,
        scorer: str = "bilinear",        # "bilinear" | "cosine"
        use_gate: bool = True,
        tau_start: float = 1.0,
        tau_end: float = 0.1,
        anneal_steps: int = 20_000,
        gate_tau: float = 1.0,
        warmup_steps: int = 2_000,
    ) -> None:
        super().__init__()
        self.m, self.use_gate, self.gate_tau = m, use_gate, gate_tau
        self.tau_start, self.tau_end = tau_start, tau_end
        self.anneal_steps, self.warmup_steps = anneal_steps, warmup_steps

        self.query_pool = TextQueryPool(d_t, d_s)
        self.scorer = (BilinearScorer(d_t, d_s) if scorer == "bilinear"
                       else CosineScorer())
        self.register_buffer("_step", torch.zeros((), dtype=torch.long))

    @property
    def tau(self) -> float:
        t = min(1.0, float(self._step) / max(1, self.anneal_steps))
        return self.tau_start + t * (self.tau_end - self.tau_start)

    def forward(
        self,
        v_local: torch.Tensor,                   # (B, k, d_t) projected crops
        h_text: torch.Tensor,                    # (B, L, d_t)
        proposal_valid: torch.Tensor,            # (B, k) bool
        text_mask: torch.Tensor | None = None,   # (B, L) bool
    ) -> DFAFOutput:
        B, k, d_t = v_local.shape

        q = self.query_pool(h_text, text_mask)                   # (B, d_t)
        s = self.scorer(v_local, q)                              # (B, k)
        s = s.masked_fill(~proposal_valid, float("-inf"))

        gate = torch.sigmoid(
            s.masked_fill(~proposal_valid, -30.0) / self.gate_tau
        )                                                        # (B, k)

        # Warm-up: pass all proposals through unweighted. Selecting before
        # L_align has shaped the score space is equivalent to random pruning
        # and can put training in a basin it never leaves.
        in_warmup = self.training and int(self._step) < self.warmup_steps
        if self.training:
            self._step += 1

        if in_warmup:
            fused = v_local * proposal_valid.unsqueeze(-1).to(v_local.dtype)
            idx = torch.arange(k, device=v_local.device).unsqueeze(0).expand(B, -1)
            return DFAFOutput(fused, idx, s, gate, q, soft=True)

        if self.training:
            # Soft path: weight all k proposals, anneal toward one-hot.
            w = torch.softmax(s / self.tau, dim=-1)              # (B, k)
            if self.use_gate:
                w = w * gate
            # Collapse to m slots by taking the m highest-weight proposals but
            # keeping the *soft* weights, so gradient reaches every proposal
            # through the softmax normaliser.
            top = w.topk(min(self.m, k), dim=-1).indices         # (B, M)
            fused = torch.gather(
                v_local, 1, top.unsqueeze(-1).expand(-1, -1, d_t)
            ) * torch.gather(w, 1, top).unsqueeze(-1)
            return DFAFOutput(fused, top, s, gate, q, soft=True)

        # Eval: hard top-M, gate as a plain multiplicative confidence.
        top = s.topk(min(self.m, k), dim=-1).indices
        fused = torch.gather(v_local, 1, top.unsqueeze(-1).expand(-1, -1, d_t))
        if self.use_gate:
            fused = fused * torch.gather(gate, 1, top).unsqueeze(-1)
        return DFAFOutput(fused, top, s, gate, q, soft=False)


def build_llm_input(
    v_global: torch.Tensor,                  # (B, 196, d_t) NEVER filtered
    fused: torch.Tensor,                     # (B, M, d_t)
    h_text: torch.Tensor,                    # (B, L, d_t)
    text_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """[global ; selected proposals ; text] -> causal self-attention.

    Llama-2 is decoder-only. There is no cross-attention here to "replace";
    visual tokens are prepended and attended to causally like any other prefix.
    """
    B = v_global.shape[0]
    embeds = torch.cat([v_global, fused, h_text], dim=1)
    vis = torch.ones(B, v_global.shape[1] + fused.shape[1],
                     dtype=torch.bool, device=embeds.device)
    if text_mask is None:
        text_mask = torch.ones(B, h_text.shape[1], dtype=torch.bool,
                               device=embeds.device)
    return embeds, torch.cat([vis, text_mask], dim=1)
