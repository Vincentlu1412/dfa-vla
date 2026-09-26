from types import SimpleNamespace

import torch
from torch import nn

from dfavla.models import DFAF, MVSM, ProposalBatch, DFAVLACore
from dfavla.models.losses import dfavla_loss as legacy_in_batch_loss


class TinyVision(nn.Module):
    def __init__(self, channels=3, dim=8):
        super().__init__()
        self.patch = nn.Conv2d(channels, dim, kernel_size=4, stride=4)

    def forward(self, x):
        return self.patch(x).flatten(2).transpose(1, 2)


class TinyLM(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.layer = nn.Linear(dim, dim)

    def forward(self, inputs_embeds, attention_mask, return_dict):
        assert return_dict
        return SimpleNamespace(last_hidden_state=self.layer(inputs_embeds))


def test_dfaf_uses_mean_only_for_scoring_and_preserves_full_text():
    module = DFAF(dim=4, top_k=2, score_mode="cosine")
    visual = torch.tensor([[[1., 0, 0, 0], [0, 1., 0, 0], [-1., 0, 0, 0]]])
    text = torch.tensor([[[1., 0, 0, 0], [1., 0, 0, 0], [99., 99., 99., 99.]]])
    mask = torch.tensor([[1, 1, 0]])
    out = module(visual, text, mask)
    assert out.selected_indices.tolist() == [[0, 1]]
    assert torch.equal(out.prompt_embeddings[:, 2:], text)
    assert torch.equal(out.prompt_attention_mask[:, 2:], mask)
    assert out.prompt_embeddings.shape == (1, 5, 4)


def test_abs_cosine_matches_current_pdf_but_changes_negative_ranking():
    visual = torch.tensor([[[1., 0], [.2, .98], [-1., 0]]])
    text = torch.tensor([[[1., 0]]])
    raw = DFAF(2, top_k=1, score_mode="cosine")(visual, text)
    absolute = DFAF(2, top_k=1, score_mode="abs_cosine")(visual, text)
    assert raw.selected_indices.item() == 0
    assert absolute.selected_indices.item() in (0, 2)


def test_mvsm_reencodes_crops_and_builds_global_plus_local_tokens():
    encoder = TinyVision(dim=8)
    mvsm = MVSM(encoder, vision_dim=8, text_dim=12, crop_size=16)
    images = torch.rand(2, 3, 32, 32)
    boxes = torch.tensor([[[0., 0., .5, .5], [.5, .5, 1., 1.]]] * 2)
    masks = torch.ones(2, 2, 32, 32)
    proposals = ProposalBatch(boxes, masks, torch.ones(2, 2, dtype=torch.bool))
    out = mvsm(images, proposals)
    assert out.global_tokens.shape == (2, 64, 8)
    assert out.local_tokens.shape == (2, 2, 8)
    assert out.projected_tokens.shape == (2, 66, 12)
    assert out.masked_crops.shape == (2, 2, 3, 16, 16)


def test_end_to_end_core_outputs_7d_action_and_backpropagates():
    mvsm = MVSM(TinyVision(dim=8), vision_dim=8, text_dim=12, crop_size=16)
    dfaf = DFAF(dim=12, top_k=2)
    model = DFAVLACore(mvsm, dfaf, TinyLM(12), nn.Sequential(nn.Linear(12, 7), nn.Tanh()))
    images = torch.rand(2, 3, 32, 32)
    proposals = ProposalBatch(
        torch.tensor([[[0., 0., .5, .5], [.5, .5, 1., 1.]]] * 2),
        torch.ones(2, 2, 32, 32),
        torch.ones(2, 2, dtype=torch.bool),
    )
    text = torch.rand(2, 4, 12)
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
    out = model(images, proposals, text, mask)
    assert out.actions.shape == (2, 7)
    out.actions.sum().backward()
    assert model.dfaf.visual_gate.weight.grad is not None
    assert torch.equal(out.dfaf.prompt_embeddings[:, 2:], text)


def test_target_rate_loss():
    gates = torch.tensor([[[.2], [.4]], [[.6], [.8]]])
    assert torch.isclose(DFAF.target_rate_loss(gates, rho=.5), torch.tensor(.2))


def test_combined_training_loss_is_finite_and_backpropagates():
    predicted = torch.randn(3, 7, requires_grad=True)
    target = torch.randn(3, 7)
    visual = torch.randn(3, 8, requires_grad=True)
    text = torch.randn(3, 8, requires_grad=True)
    gates = torch.sigmoid(torch.randn(3, 5, 1, requires_grad=True))
    losses = legacy_in_batch_loss(predicted, target, visual, text, gates, rho=.5)
    assert torch.isfinite(losses.total)
    losses.total.backward()
    assert predicted.grad is not None
    assert visual.grad is not None
