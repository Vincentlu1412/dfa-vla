"""Sparse visual-prefix adapter for a pretrained Hugging Face OpenVLA model.

The adapter deliberately reuses OpenVLA's fused DINOv2+SigLIP vision encoder,
multimodal projector, causal language model, and action-token decoder.  The
only new path is: re-encode optional SAM crops, append one token per crop,
retrieve K instruction-relevant visual tokens, and insert those tokens at the
same location where OpenVLA normally inserts its 256 image tokens.

This avoids two invalid assumptions in the earlier prototype: a random
DINO-to-LLaMA projection is not semantically aligned at initialization, and a
continuous action head is not a controlled comparison with OpenVLA's action
token decoder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F


IGNORE_INDEX = -100


@dataclass
class SparsePrefixBatch:
    """Inputs passed to OpenVLA's language model after sparse retrieval."""

    inputs_embeds: Tensor
    attention_mask: Tensor
    labels: Tensor | None
    candidates: Tensor
    candidate_valid: Tensor
    selected_tokens: Tensor
    selected_indices: Tensor
    selected_scores: Tensor
    selected_valid: Tensor
    gates: Tensor
    text_context: Tensor
    visual_start: int

    @property
    def visual_stop(self) -> int:
        return self.visual_start + self.selected_tokens.shape[1]


@dataclass
class SparseOpenVLAOutput:
    """Training output with the original causal-LM result and DFA metadata."""

    loss: Tensor
    action_loss: Tensor
    gate_loss: Tensor
    language_output: Any
    prefix: SparsePrefixBatch


def _masked_mean(tokens: Tensor, mask: Tensor) -> Tensor:
    if tokens.ndim != 3 or mask.shape != tokens.shape[:2]:
        raise ValueError("tokens must be [B,L,D] and mask must be [B,L]")
    weights = mask.to(tokens.dtype).unsqueeze(-1)
    denom = weights.sum(dim=1).clamp_min(1)
    return (tokens * weights).sum(dim=1) / denom


def _module_needs_grad(module: nn.Module) -> bool:
    return any(parameter.requires_grad for parameter in module.parameters())


class OpenVLASparsePrefix(nn.Module):
    """Instruction-conditioned sparse-prefix adapter around pretrained OpenVLA.

    ``base_model`` must expose the attributes used by the public OpenVLA HF
    implementation: ``vision_backbone``, ``projector``, ``language_model``,
    ``get_input_embeddings()``, ``config.text_config.hidden_size``,
    ``get_action_dim()`` and ``get_action_stats()``.

    The pretrained vision path is normally frozen.  It is still run with
    gradients when a caller explicitly marks any vision/projector parameter
    trainable, which keeps this module usable for a documented ablation.
    """

    def __init__(
        self,
        base_model: nn.Module,
        top_k: int | None = 5,
        rho: float = 0.9,
        lambda_gate: float = 0.01,
        gate_mode: str = "learned",
        score_mode: str = "cosine",
        crop_encode_chunk_size: int = 8,
    ) -> None:
        super().__init__()
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive or None")
        if not 0 < rho < 1:
            raise ValueError("rho must lie strictly between 0 and 1")
        if lambda_gate < 0:
            raise ValueError("lambda_gate must be nonnegative")
        if gate_mode not in {"learned", "ones"}:
            raise ValueError("gate_mode must be learned or ones")
        if score_mode not in {"cosine", "abs_cosine"}:
            raise ValueError("score_mode must be cosine or abs_cosine")
        if crop_encode_chunk_size <= 0:
            raise ValueError("crop_encode_chunk_size must be positive")

        self.base_model = base_model
        self.top_k = top_k
        self.rho = float(rho)
        self.lambda_gate = float(lambda_gate)
        self.gate_mode = gate_mode
        self.score_mode = score_mode
        self.crop_encode_chunk_size = int(crop_encode_chunk_size)
        dim = int(base_model.config.text_config.hidden_size)
        self.dim = dim

        # Global patch positions are already encoded by OpenVLA's vision
        # backbone.  Only crop tokens need their absolute source-image box.
        self.local_position_projection = nn.Linear(4, dim, bias=False)
        nn.init.zeros_(self.local_position_projection.weight)
        self.visual_gate = nn.Linear(dim, 1, bias=False)
        self.text_gate = nn.Linear(dim, 1, bias=False)
        nn.init.zeros_(self.visual_gate.weight)
        nn.init.zeros_(self.text_gate.weight)
        initial_logit = float(np.log(rho / (1.0 - rho)))
        self.gate_bias = nn.Parameter(torch.tensor(initial_logit))
        if gate_mode == "ones":
            self.visual_gate.requires_grad_(False)
            self.text_gate.requires_grad_(False)
            self.gate_bias.requires_grad_(False)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def freeze_pretrained(self) -> None:
        """Freeze OpenVLA while leaving the sparse adapter trainable."""
        self.base_model.requires_grad_(False)
        self.base_model.eval()
        if self.gate_mode == "learned":
            self.local_position_projection.requires_grad_(True)
            self.visual_gate.requires_grad_(True)
            self.text_gate.requires_grad_(True)
            self.gate_bias.requires_grad_(True)

    def _encode_projected_patches(self, pixel_values: Tensor) -> Tensor:
        if pixel_values.ndim != 4:
            raise ValueError("pixel_values must have shape [B,C,H,W]")
        trainable = _module_needs_grad(self.base_model.vision_backbone) or _module_needs_grad(
            self.base_model.projector
        )
        with torch.set_grad_enabled(torch.is_grad_enabled() and trainable):
            patches = self.base_model.vision_backbone(pixel_values)
            projected = self.base_model.projector(patches)
        if projected.ndim != 3 or projected.shape[-1] != self.dim:
            raise ValueError(f"OpenVLA projector must return [B,N,{self.dim}]")
        return projected

    def encode_candidates(
        self,
        pixel_values: Tensor,
        crop_pixel_values: Tensor | None = None,
        crop_boxes: Tensor | None = None,
        crop_valid: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return global patch tokens plus one projected token per SAM crop."""
        global_tokens = self._encode_projected_patches(pixel_values)
        batch = global_tokens.shape[0]
        global_valid = torch.ones(
            global_tokens.shape[:2], dtype=torch.bool, device=global_tokens.device
        )
        if crop_pixel_values is None:
            return global_tokens, global_valid
        if crop_pixel_values.ndim != 5 or crop_pixel_values.shape[0] != batch:
            raise ValueError("crop_pixel_values must have shape [B,M,C,H,W]")
        count = crop_pixel_values.shape[1]
        if crop_boxes is None or crop_boxes.shape != (batch, count, 4):
            raise ValueError("crop_boxes must have shape [B,M,4]")
        if crop_valid is None:
            crop_valid = torch.ones((batch, count), dtype=torch.bool, device=pixel_values.device)
        if crop_valid.shape != (batch, count):
            raise ValueError("crop_valid must have shape [B,M]")
        if torch.any(crop_boxes < 0) or torch.any(crop_boxes > 1):
            raise ValueError("crop_boxes must be normalized to [0,1]")
        if count == 0:
            return global_tokens, global_valid

        flat = crop_pixel_values.reshape(-1, *crop_pixel_values.shape[2:])
        crop_patches = torch.cat(
            [
                self._encode_projected_patches(flat[start : start + self.crop_encode_chunk_size])
                for start in range(0, flat.shape[0], self.crop_encode_chunk_size)
            ],
            dim=0,
        )
        local_tokens = crop_patches.mean(dim=1).reshape(batch, count, self.dim)
        position = self.local_position_projection(
            crop_boxes.to(device=local_tokens.device, dtype=torch.float32)
        ).to(local_tokens.dtype)
        local_tokens = local_tokens + position
        candidates = torch.cat((global_tokens, local_tokens), dim=1)
        valid = torch.cat((global_valid, crop_valid.to(global_valid.device).bool()), dim=1)
        return candidates, valid

    def _instruction_mask(
        self,
        attention_mask: Tensor,
        labels: Tensor | None,
        instruction_mask: Tensor | None,
    ) -> Tensor:
        if instruction_mask is None:
            instruction_mask = attention_mask.bool()
            if labels is not None:
                instruction_mask = instruction_mask & labels.eq(IGNORE_INDEX)
        if instruction_mask.shape != attention_mask.shape:
            raise ValueError("instruction_mask must match attention_mask")
        instruction_mask = instruction_mask.bool() & attention_mask.bool()
        # The BOS embedding is a format marker, not instruction content.
        if instruction_mask.shape[1] > 1:
            instruction_mask = instruction_mask.clone()
            instruction_mask[:, 0] = False
        if torch.any(instruction_mask.sum(dim=1) == 0):
            raise ValueError("Every sample needs at least one instruction token")
        return instruction_mask

    def build_prefix(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        pixel_values: Tensor,
        labels: Tensor | None = None,
        crop_pixel_values: Tensor | None = None,
        crop_boxes: Tensor | None = None,
        crop_valid: Tensor | None = None,
        instruction_mask: Tensor | None = None,
    ) -> SparsePrefixBatch:
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError("input_ids and attention_mask must have shape [B,L]")
        if labels is not None and labels.shape != input_ids.shape:
            raise ValueError("labels must match input_ids")
        if input_ids.shape[0] != pixel_values.shape[0]:
            raise ValueError("text and image batch sizes differ")

        text_embeddings = self.base_model.get_input_embeddings()(input_ids)
        mask = self._instruction_mask(attention_mask, labels, instruction_mask)
        text_context = _masked_mean(text_embeddings, mask)
        candidates, candidate_valid = self.encode_candidates(
            pixel_values, crop_pixel_values, crop_boxes, crop_valid
        )
        if candidates.shape[0] != input_ids.shape[0]:
            raise ValueError("candidate batch size differs from text batch size")

        visual_unit = F.normalize(candidates.float(), dim=-1, eps=1e-6)
        text_unit = F.normalize(text_context.float(), dim=-1, eps=1e-6)
        scores = torch.einsum("bnd,bd->bn", visual_unit, text_unit)
        if self.score_mode == "abs_cosine":
            scores = scores.abs()
        scores = scores.masked_fill(~candidate_valid, -torch.inf)
        k = candidates.shape[1] if self.top_k is None else self.top_k
        if self.top_k is not None and torch.any(candidate_valid.sum(dim=1) < k):
            raise ValueError(f"Each sample must contain at least K={k} valid candidates")
        if self.top_k is None:
            selected_indices = torch.arange(k, device=candidates.device).expand(candidates.shape[0], -1)
        else:
            selected_indices = torch.topk(scores, k=k, dim=1).indices.sort(dim=1).values
        gather = selected_indices.unsqueeze(-1).expand(-1, -1, self.dim)
        selected = candidates.gather(1, gather)
        selected_scores = scores.gather(1, selected_indices)
        selected_valid = candidate_valid.gather(1, selected_indices)

        if self.gate_mode == "ones":
            gates = torch.ones((*selected.shape[:2], 1), dtype=selected.dtype, device=selected.device)
        else:
            logits = self.visual_gate(selected.float()) + self.text_gate(text_context.float()).unsqueeze(1)
            gates = torch.sigmoid(logits + self.gate_bias)
        selected_tokens = selected * gates.to(selected.dtype) * selected_valid.unsqueeze(-1)

        # Match public OpenVLA exactly: [BOS, visual prefix, remaining text].
        prefix_embeddings = torch.cat(
            (text_embeddings[:, :1], selected_tokens, text_embeddings[:, 1:]), dim=1
        )
        visual_attention = selected_valid.to(
            dtype=attention_mask.dtype, device=attention_mask.device
        )
        prefix_attention = torch.cat(
            (attention_mask[:, :1], visual_attention, attention_mask[:, 1:]), dim=1
        )
        prefix_labels = None
        if labels is not None:
            ignored = torch.full(
                (input_ids.shape[0], k), IGNORE_INDEX, dtype=labels.dtype, device=labels.device
            )
            prefix_labels = torch.cat((labels[:, :1], ignored, labels[:, 1:]), dim=1)

        return SparsePrefixBatch(
            inputs_embeds=prefix_embeddings,
            attention_mask=prefix_attention,
            labels=prefix_labels,
            candidates=candidates,
            candidate_valid=candidate_valid,
            selected_tokens=selected_tokens,
            selected_indices=selected_indices,
            selected_scores=selected_scores,
            selected_valid=selected_valid,
            gates=gates,
            text_context=text_context,
            visual_start=1,
        )

    def gate_target_loss(self, gates: Tensor, selected_valid: Tensor) -> Tensor:
        if self.gate_mode == "ones":
            return gates.sum() * 0
        valid = selected_valid.float()
        mean_gate = (gates.float().squeeze(-1) * valid).sum(1) / valid.sum(1).clamp_min(1)
        return (mean_gate - self.rho).abs().mean()

    def forward(
        self,
        *,
        input_ids: Tensor,
        attention_mask: Tensor,
        pixel_values: Tensor,
        labels: Tensor,
        crop_pixel_values: Tensor | None = None,
        crop_boxes: Tensor | None = None,
        crop_valid: Tensor | None = None,
        instruction_mask: Tensor | None = None,
        output_attentions: bool = False,
    ) -> SparseOpenVLAOutput:
        prefix = self.build_prefix(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            labels=labels,
            crop_pixel_values=crop_pixel_values,
            crop_boxes=crop_boxes,
            crop_valid=crop_valid,
            instruction_mask=instruction_mask,
        )
        if prefix.labels is None:
            raise ValueError("Training forward requires labels")
        language_output = self.base_model.language_model(
            input_ids=None,
            inputs_embeds=prefix.inputs_embeds,
            attention_mask=prefix.attention_mask,
            labels=prefix.labels,
            use_cache=False,
            output_attentions=output_attentions,
            return_dict=True,
        )
        if language_output.loss is None:
            raise RuntimeError("OpenVLA language model did not return action-token loss")
        action_loss = language_output.loss
        gate_loss = self.gate_target_loss(prefix.gates, prefix.selected_valid)
        loss = action_loss + self.lambda_gate * gate_loss
        return SparseOpenVLAOutput(loss, action_loss, gate_loss, language_output, prefix)

    @torch.inference_mode()
    def generate_action_token_ids(
        self,
        *,
        input_ids: Tensor,
        attention_mask: Tensor,
        pixel_values: Tensor,
        unnorm_key: str | None = None,
        crop_pixel_values: Tensor | None = None,
        crop_boxes: Tensor | None = None,
        crop_valid: Tensor | None = None,
    ) -> tuple[Tensor, SparsePrefixBatch]:
        if input_ids.shape[0] != 1:
            raise ValueError("Greedy action generation currently requires batch size 1")
        prefix = self.build_prefix(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            crop_pixel_values=crop_pixel_values,
            crop_boxes=crop_boxes,
            crop_valid=crop_valid,
        )
        action_dim = int(self.base_model.get_action_dim(unnorm_key))
        output = self.base_model.language_model(
            input_ids=None,
            inputs_embeds=prefix.inputs_embeds,
            attention_mask=prefix.attention_mask,
            use_cache=True,
            return_dict=True,
        )
        generated = []
        for step in range(action_dim):
            token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
            generated.append(token)
            if step + 1 < action_dim:
                output = self.base_model.language_model(
                    input_ids=token,
                    past_key_values=output.past_key_values,
                    use_cache=True,
                    return_dict=True,
                )
        return torch.cat(generated, dim=1), prefix

    def decode_action_ids(self, token_ids: Tensor, unnorm_key: str | None = None) -> np.ndarray:
        """Decode OpenVLA action-token IDs with the checkpoint's own statistics."""
        ids = token_ids.detach().cpu().numpy().reshape(-1)
        vocab_size = int(self.base_model.vocab_size)
        bins = np.asarray(self.base_model.bin_centers)
        discretized = np.clip(vocab_size - ids - 1, 0, len(bins) - 1)
        normalized = bins[discretized]
        stats = self.base_model.get_action_stats(unnorm_key)
        mask = np.asarray(stats.get("mask", np.ones_like(stats["q01"], dtype=bool)), dtype=bool)
        high, low = np.asarray(stats["q99"]), np.asarray(stats["q01"])
        return np.where(mask, 0.5 * (normalized + 1) * (high - low) + low, normalized)


def configure_lora(
    model: OpenVLASparsePrefix,
    *,
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
    target_modules: tuple[str, ...] = ("q_proj", "v_proj"),
) -> OpenVLASparsePrefix:
    """Freeze OpenVLA and add a small LoRA adapter to its causal decoder."""
    if rank <= 0 or alpha <= 0 or not 0 <= dropout < 1:
        raise ValueError("Invalid LoRA configuration")
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise RuntimeError("Install the openvla_train extra to enable LoRA") from exc
    model.freeze_pretrained()
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=list(target_modules),
        bias="none",
        task_type="CAUSAL_LM",
        init_lora_weights="gaussian",
    )
    model.base_model.language_model = get_peft_model(model.base_model.language_model, config)
    return model


def action_query_positions(labels: Tensor, visual_tokens: int) -> list[Tensor]:
    """Map teacher-forced action labels to the queries that predict them.

    Hugging Face causal LMs shift labels internally.  A label at original text
    position ``j`` is predicted by query ``j-1``; inserting K visual tokens
    after BOS shifts every such query at position >=1 by K.
    """
    if labels.ndim != 2 or visual_tokens <= 0:
        raise ValueError("labels must be [B,L] and visual_tokens must be positive")
    result = []
    for row in labels:
        target = torch.where(row.ne(IGNORE_INDEX))[0]
        target = target[target > 0]
        queries = target - 1
        queries = queries + (queries >= 1).to(queries.dtype) * visual_tokens
        result.append(queries)
    return result


def candidate_target_overlap(
    target_mask: Tensor,
    proposal_masks: Tensor,
    candidate_valid: Tensor,
    *,
    global_grid_side: int = 16,
) -> Tensor:
    """Map a simulator target mask to global-patch and SAM-crop candidates.

    The global score is the target-pixel fraction in each OpenVLA patch.  The
    local score is intersection divided by proposal area.  This returns soft
    overlap weights in ``[0,1]`` so attention mass is not inflated by counting
    a barely touching proposal as a fully target-aligned token.
    """
    if target_mask.ndim != 3:
        raise ValueError("target_mask must be [B,H,W]")
    if proposal_masks.ndim != 4 or proposal_masks.shape[0] != target_mask.shape[0]:
        raise ValueError("proposal_masks must be [B,M,H,W]")
    if proposal_masks.shape[-2:] != target_mask.shape[-2:]:
        raise ValueError("target and proposal masks must share image resolution")
    if global_grid_side <= 0:
        raise ValueError("global_grid_side must be positive")
    expected = global_grid_side**2 + proposal_masks.shape[1]
    if candidate_valid.shape != (target_mask.shape[0], expected):
        raise ValueError("candidate_valid does not match global grid plus proposals")

    target = target_mask.float().unsqueeze(1)
    global_overlap = F.adaptive_avg_pool2d(
        target, (global_grid_side, global_grid_side)
    ).flatten(1)
    proposals = proposal_masks.float()
    intersection = (proposals * target).flatten(2).sum(-1)
    local_overlap = intersection / proposals.flatten(2).sum(-1).clamp_min(1)
    overlap = torch.cat((global_overlap, local_overlap), dim=1)
    return overlap.clamp(0, 1) * candidate_valid.to(overlap.dtype)


def selected_target_attention_mass(
    attentions: tuple[Tensor, ...] | list[Tensor],
    labels: Tensor,
    prefix: SparsePrefixBatch,
    candidate_target_overlap: Tensor,
) -> dict[str, float]:
    """Measure first-action-query attention to selected target visual tokens.

    Reports absolute target mass and target mass conditioned on visual keys.
    The first quantity prevents pruning from looking artificially perfect when
    total visual attention collapses.
    """
    if not attentions:
        raise ValueError("No attention tensors were returned")
    if candidate_target_overlap.shape != prefix.candidate_valid.shape:
        raise ValueError("candidate_target_overlap must match all candidates")
    overlap = candidate_target_overlap.float()
    if torch.any(overlap < 0) or torch.any(overlap > 1):
        raise ValueError("candidate_target_overlap must lie in [0,1]")
    selected_overlap = overlap.gather(1, prefix.selected_indices)
    queries = action_query_positions(labels, prefix.selected_tokens.shape[1])
    per_layer_absolute, per_layer_conditional = [], []
    for layer in attentions:
        if layer.ndim != 4:
            raise ValueError("Each attention tensor must be [B,H,Q,K]")
        absolute, conditional = [], []
        for batch_index, query_indices in enumerate(queries):
            if query_indices.numel() == 0:
                continue
            query = int(query_indices[0])
            visual = layer[batch_index, :, query, prefix.visual_start : prefix.visual_stop].float().mean(0)
            target_mass = (visual * selected_overlap[batch_index]).sum()
            visual_mass = visual.sum()
            absolute.append(target_mass)
            conditional.append(target_mass / visual_mass.clamp_min(1e-12))
        if absolute:
            per_layer_absolute.append(torch.stack(absolute).mean())
            per_layer_conditional.append(torch.stack(conditional).mean())
    if not per_layer_absolute:
        raise ValueError("No action label was available for attention measurement")
    return {
        "target_mass_absolute": float(torch.stack(per_layer_absolute).mean().item()),
        "target_mass_given_visual": float(torch.stack(per_layer_conditional).mean().item()),
    }
