"""Shape and gradient smoke tests. CPU, tiny dims, no checkpoints needed.

Run:  python -m pytest tests/ -q      (or just: python tests/test_smoke.py)

The gradient tests are the point. A selector that silently receives no gradient
looks fine in training logs and produces a model that prunes at random, which
is exactly the failure mode that is impossible to detect from a success-rate
table alone.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from dfa_vla.mvsm import MVSM, MVSMOutput, RoIAlignMVSM
from dfa_vla.dfaf import DFAF, build_llm_input
from dfa_vla.losses import DFAVLALoss, align_infonce, gate_bce, gate_metrics

B, K, L = 2, 8, 6
D_V, D_T, D_S = 32, 48, 16
IMG, GRID = 56, 4          # 56 / 14 == 4x4 patch grid
M = 3


class TinyDINO(nn.Module):
    """Stand-in for DINOv2: patchify 14x14, linear embed. Same interface."""

    def __init__(self, d_v: int = D_V, patch: int = 14) -> None:
        super().__init__()
        self.patch = patch
        self.proj = nn.Conv2d(3, d_v, kernel_size=patch, stride=patch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)      # (B, N, d_v)


def _batch():
    img = torch.rand(B, 3, IMG, IMG)
    boxes = torch.tensor([[10.0, 10.0, 40.0, 40.0]]).repeat(B, K, 1)
    valid = torch.ones(B, K, dtype=torch.bool)
    valid[1, 5:] = False                                    # ragged proposals
    masks = (torch.rand(B, K, IMG, IMG) > 0.5).float()
    h_text = torch.randn(B, L, D_T)
    text_mask = torch.ones(B, L, dtype=torch.bool)
    text_mask[1, 4:] = False                                # ragged instruction
    return img, boxes, valid, masks, h_text, text_mask


def test_mvsm_shapes():
    img, boxes, valid, masks, *_ = _batch()
    out = MVSM(TinyDINO(), d_v=D_V, d_t=D_T, k_max=K, crop_size=IMG)(
        img, boxes, valid, masks)

    assert isinstance(out, MVSMOutput)
    assert out.v_global.shape == (B, GRID * GRID, D_T)
    assert out.v_local.shape == (B, K, D_T)
    assert out.proposal_valid.shape == (B, K)
    # padded proposal slots must be exactly zero
    assert torch.allclose(out.v_local[1, 5:], torch.zeros(3, D_T))
    print("  mvsm shapes                     OK")


def test_roialign_arm_matches_interface():
    img, boxes, valid, masks, *_ = _batch()
    out = RoIAlignMVSM(TinyDINO(), d_v=D_V, d_t=D_T, k_max=K, grid=GRID)(
        img, boxes, valid, masks)
    assert out.v_global.shape == (B, GRID * GRID, D_T)
    assert out.v_local.shape == (B, K, D_T)
    print("  roialign ablation arm interface OK")


def test_dfaf_train_and_eval_shapes():
    *_, h_text, text_mask = _batch()
    v_local = torch.randn(B, K, D_T)
    valid = torch.ones(B, K, dtype=torch.bool)
    valid[1, 5:] = False

    dfaf = DFAF(d_t=D_T, m=M, d_s=D_S, warmup_steps=0, anneal_steps=10)

    dfaf.train()
    tr = dfaf(v_local, h_text, valid, text_mask)
    assert tr.fused.shape == (B, M, D_T) and tr.soft

    dfaf.eval()
    ev = dfaf(v_local, h_text, valid, text_mask)
    assert ev.fused.shape == (B, M, D_T) and not ev.soft
    assert ev.scores.shape == (B, K) and ev.gate.shape == (B, K)
    # invalid proposals must never be selected
    assert not (ev.indices[1] >= 5).any()
    print("  dfaf train/eval shapes          OK")


def test_warmup_passes_all_proposals():
    *_, h_text, text_mask = _batch()
    v_local = torch.randn(B, K, D_T)
    valid = torch.ones(B, K, dtype=torch.bool)
    dfaf = DFAF(d_t=D_T, m=M, d_s=D_S, warmup_steps=5).train()
    assert dfaf(v_local, h_text, valid, text_mask).fused.shape == (B, K, D_T)
    print("  warm-up bypass                  OK")


def test_gradient_reaches_selector():
    """The load-bearing test: L_align must move the scorer and query pool."""
    *_, h_text, text_mask = _batch()
    v_local = torch.randn(B, K, D_T, requires_grad=True)
    valid = torch.ones(B, K, dtype=torch.bool)
    target = torch.tensor([2, 0])

    dfaf = DFAF(d_t=D_T, m=M, d_s=D_S, warmup_steps=0).train()
    out = dfaf(v_local, h_text, valid, text_mask)

    loss = align_infonce(out.query, v_local, target, valid, dfaf.scorer)
    loss += gate_bce(out.gate, target, valid)
    loss.backward()

    for name, p in dfaf.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, f"no grad: {name}"
    assert v_local.grad.abs().sum() > 0
    print("  gradient reaches scorer + query OK")


def test_gradient_flows_to_unselected_proposals():
    """Soft path must not starve non-top-M proposals of gradient, or the
    selector can never revise an early bad ranking."""
    *_, h_text, text_mask = _batch()
    v_local = torch.randn(B, K, D_T, requires_grad=True)
    valid = torch.ones(B, K, dtype=torch.bool)

    dfaf = DFAF(d_t=D_T, m=M, d_s=D_S, warmup_steps=0).train()
    out = dfaf(v_local, h_text, valid, text_mask)
    out.fused.sum().backward()

    per_proposal = v_local.grad.abs().sum(dim=-1)            # (B, K)
    assert (per_proposal > 0).sum() > B * M, (
        "gradient only reached the selected proposals -- the softmax "
        "normaliser is not connecting the rest"
    )
    print("  gradient reaches unselected     OK")


def test_llm_input_assembly():
    v_global = torch.randn(B, GRID * GRID, D_T)
    fused = torch.randn(B, M, D_T)
    h_text = torch.randn(B, L, D_T)
    text_mask = torch.ones(B, L, dtype=torch.bool)
    text_mask[1, 4:] = False

    embeds, attn = build_llm_input(v_global, fused, h_text, text_mask)
    n = GRID * GRID + M + L
    assert embeds.shape == (B, n, D_T) and attn.shape == (B, n)
    assert attn[:, : GRID * GRID + M].all()                  # visual always on
    assert not attn[1, -2:].any()                            # text padding off
    print("  llm input assembly              OK")


def test_full_loss_and_metrics():
    *_, h_text, text_mask = _batch()
    v_local = torch.randn(B, K, D_T)
    valid = torch.ones(B, K, dtype=torch.bool)
    target = torch.tensor([2, -1])                           # one unlabelled

    dfaf = DFAF(d_t=D_T, m=M, d_s=D_S, warmup_steps=0).train()
    out = dfaf(v_local, h_text, valid, text_mask)

    total, logs = DFAVLALoss()(
        pred_action=torch.randn(B, 7), target_action=torch.randn(B, 7),
        query=out.query, v_local=v_local, gate=out.gate,
        target_idx=target, proposal_valid=valid, scorer=dfaf.scorer, m=M,
    )
    assert torch.isfinite(total)
    assert "gate/precision_at_m" in logs and "loss/gate" in logs
    print("  full loss + gate metrics        OK")


def test_unlabelled_samples_are_skipped():
    v_local = torch.randn(B, K, D_T)
    valid = torch.ones(B, K, dtype=torch.bool)
    q = torch.randn(B, D_T)
    none = torch.tensor([-1, -1])
    assert align_infonce(q, v_local, none, valid) == 0.0
    assert gate_bce(torch.rand(B, K), none, valid) == 0.0
    assert gate_metrics(torch.rand(B, K), none, valid) == {}
    print("  unlabelled samples skipped      OK")


if __name__ == "__main__":
    torch.manual_seed(0)
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    print(f"\nrunning {len(fns)} smoke tests\n")
    for fn in fns:
        fn()
    print("\nall passed\n")
