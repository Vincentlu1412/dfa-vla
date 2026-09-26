from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from dfavla.models.openvla_sparse import (
    IGNORE_INDEX,
    OpenVLASparsePrefix,
    action_query_positions,
    candidate_target_overlap,
    selected_target_attention_mass,
)


class FakeVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 6, 2, 2, bias=False)

    def forward(self, pixels):
        return self.conv(pixels).flatten(2).transpose(1, 2)


class FakeCausalLM(nn.Module):
    def __init__(self, dim=8, vocab=32):
        super().__init__()
        self.token_embed = nn.Embedding(vocab, dim)
        self.rnn = nn.GRU(dim, dim, batch_first=True)
        self.head = nn.Linear(dim, vocab)

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        labels=None,
        past_key_values=None,
        use_cache=False,
        output_attentions=False,
        return_dict=True,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.token_embed(input_ids)
        hidden, state = self.rnn(inputs_embeds, past_key_values)
        logits = self.head(hidden)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                labels[:, 1:].reshape(-1),
                ignore_index=IGNORE_INDEX,
            )
        attentions = None
        if output_attentions:
            length = hidden.shape[1]
            a = torch.ones(hidden.shape[0], 2, length, length, device=hidden.device)
            a = torch.tril(a)
            a = a / a.sum(-1, keepdim=True).clamp_min(1)
            attentions = (a,)
        return SimpleNamespace(
            logits=logits,
            loss=loss,
            past_key_values=state if use_cache else None,
            attentions=attentions,
        )


class FakeOpenVLA(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=8))
        self.vision_backbone = FakeVision()
        self.projector = nn.Linear(6, 8, bias=False)
        self.embedding = nn.Embedding(32, 8)
        self.language_model = FakeCausalLM()
        self.vocab_size = 32
        self.bin_centers = np.linspace(-1, 1, 31)

    def get_input_embeddings(self):
        return self.embedding

    def get_action_dim(self, _key=None):
        return 2

    def get_action_stats(self, _key=None):
        return {"q01": np.array([-2.0, -1.0]), "q99": np.array([2.0, 3.0])}


def inputs():
    ids = torch.tensor([[1, 2, 3, 29, 30]])
    attention = torch.ones_like(ids)
    labels = torch.tensor([[IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 29, 30]])
    pixels = torch.rand(1, 3, 4, 4)
    crops = torch.rand(1, 2, 3, 4, 4)
    boxes = torch.tensor([[[0.0, 0.0, 0.5, 0.5], [0.5, 0.5, 1.0, 1.0]]])
    return ids, attention, labels, pixels, crops, boxes


def test_sparse_prefix_reuses_openvla_layout_and_action_decoder():
    torch.manual_seed(4)
    base = FakeOpenVLA()
    model = OpenVLASparsePrefix(base, top_k=3, rho=0.9)
    ids, attention, labels, pixels, crops, boxes = inputs()
    prefix = model.build_prefix(
        input_ids=ids,
        attention_mask=attention,
        labels=labels,
        pixel_values=pixels,
        crop_pixel_values=crops,
        crop_boxes=boxes,
    )
    # Four global patches + two local candidates, then exactly K are inserted
    # after BOS, matching OpenVLA's public multimodal layout.
    assert prefix.candidates.shape == (1, 6, 8)
    assert prefix.inputs_embeds.shape == (1, 8, 8)
    assert prefix.labels.tolist()[0][1:4] == [IGNORE_INDEX] * 3
    assert torch.equal(prefix.inputs_embeds[:, :1], base.embedding(ids)[:, :1])
    assert torch.equal(prefix.inputs_embeds[:, 4:], base.embedding(ids)[:, 1:])


def test_invalid_padded_crop_is_never_selected():
    torch.manual_seed(5)
    model = OpenVLASparsePrefix(FakeOpenVLA(), top_k=5)
    ids, attention, labels, pixels, crops, boxes = inputs()
    prefix = model.build_prefix(
        input_ids=ids,
        attention_mask=attention,
        labels=labels,
        pixel_values=pixels,
        crop_pixel_values=crops,
        crop_boxes=boxes,
        crop_valid=torch.tensor([[True, False]]),
    )
    assert 5 not in prefix.selected_indices.tolist()[0]


def test_all_candidates_masks_invalid_padding_instead_of_rejecting_batch():
    torch.manual_seed(51)
    model = OpenVLASparsePrefix(FakeOpenVLA(), top_k=None)
    ids, attention, labels, pixels, crops, boxes = inputs()
    prefix = model.build_prefix(
        input_ids=ids,
        attention_mask=attention,
        labels=labels,
        pixel_values=pixels,
        crop_pixel_values=crops,
        crop_boxes=boxes,
        crop_valid=torch.tensor([[True, False]]),
    )
    assert prefix.selected_valid.tolist() == [[True, True, True, True, True, False]]
    assert prefix.attention_mask[0, prefix.visual_start : prefix.visual_stop].tolist() == [1, 1, 1, 1, 1, 0]
    assert torch.count_nonzero(prefix.selected_tokens[0, -1]) == 0


def test_frozen_openvla_gets_no_grad_but_sparse_adapter_does():
    torch.manual_seed(6)
    model = OpenVLASparsePrefix(FakeOpenVLA(), top_k=3, rho=0.9)
    model.freeze_pretrained()
    ids, attention, labels, pixels, crops, boxes = inputs()
    output = model(
        input_ids=ids,
        attention_mask=attention,
        labels=labels,
        pixel_values=pixels,
        crop_pixel_values=crops,
        crop_boxes=boxes,
    )
    output.loss.backward()
    assert torch.isfinite(output.loss)
    assert model.visual_gate.weight.grad is not None
    assert model.local_position_projection.weight.grad is not None
    assert all(parameter.grad is None for parameter in model.base_model.parameters())


def test_greedy_action_generation_and_checkpoint_decode():
    torch.manual_seed(7)
    model = OpenVLASparsePrefix(FakeOpenVLA(), top_k=3)
    ids, attention, _, pixels, crops, boxes = inputs()
    token_ids, _ = model.generate_action_token_ids(
        input_ids=ids[:, :3],
        attention_mask=attention[:, :3],
        pixel_values=pixels,
        crop_pixel_values=crops,
        crop_boxes=boxes,
    )
    assert token_ids.shape == (1, 2)
    action = model.decode_action_ids(token_ids)
    assert action.shape == (2,)
    assert np.isfinite(action).all()


def test_attention_measurement_uses_shifted_action_query_and_absolute_mass():
    torch.manual_seed(8)
    model = OpenVLASparsePrefix(FakeOpenVLA(), top_k=3)
    ids, attention, labels, pixels, crops, boxes = inputs()
    output = model(
        input_ids=ids,
        attention_mask=attention,
        labels=labels,
        pixel_values=pixels,
        crop_pixel_values=crops,
        crop_boxes=boxes,
        output_attentions=True,
    )
    assert action_query_positions(labels, 3)[0].tolist() == [5, 6]
    target = torch.zeros_like(output.prefix.candidate_valid)
    target.scatter_(1, output.prefix.selected_indices[:, :1], True)
    mass = selected_target_attention_mass(
        output.language_output.attentions, labels, output.prefix, target
    )
    assert 0 < mass["target_mass_absolute"] < 1
    assert 0 < mass["target_mass_given_visual"] <= 1


def test_candidate_target_overlap_maps_global_grid_and_local_masks():
    target = torch.zeros(1, 4, 4, dtype=torch.bool)
    target[:, :2, :2] = True
    proposals = torch.zeros(1, 2, 4, 4, dtype=torch.bool)
    proposals[:, 0, :2, :2] = True
    proposals[:, 1, 2:, 2:] = True
    valid = torch.tensor([[True, True, True, True, True, False]])
    overlap = candidate_target_overlap(
        target, proposals, valid, global_grid_side=2
    )
    assert overlap.shape == (1, 6)
    assert overlap[0, :4].tolist() == [1.0, 0.0, 0.0, 0.0]
    assert overlap[0, 4:].tolist() == [1.0, 0.0]
