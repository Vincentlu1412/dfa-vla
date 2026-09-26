"""Composition of MVSM, DFAF and a supplied causal language backbone."""

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from .dfaf import DFAFOutput
from .mvsm import MVSMOutput, ProposalBatch


@dataclass
class DFAVLACoreOutput:
    actions: Tensor
    mvsm: MVSMOutput
    dfaf: DFAFOutput
    language_output: Any


class DFAVLACore(nn.Module):
    """Executable model core; checkpoint/training provenance remains external.

    The supplied ``language_model`` must accept ``inputs_embeds``,
    ``attention_mask`` and ``return_dict=True``, and return
    ``last_hidden_state``. The action head reads the final non-padding text
    position, so no pooled text replaces the instruction sequence.
    """

    def __init__(self, mvsm: nn.Module, dfaf: nn.Module, language_model: nn.Module, action_head: nn.Module):
        super().__init__()
        self.mvsm = mvsm
        self.dfaf = dfaf
        self.language_model = language_model
        self.action_head = action_head

    def forward(
        self,
        images: Tensor,
        proposals: ProposalBatch,
        text_tokens: Tensor,
        text_attention_mask: Tensor,
    ) -> DFAVLACoreOutput:
        mvsm_out = self.mvsm(images, proposals)
        dfaf_out = self.dfaf(mvsm_out.projected_tokens, text_tokens, text_attention_mask)
        lm_out = self.language_model(
            inputs_embeds=dfaf_out.prompt_embeddings,
            attention_mask=dfaf_out.prompt_attention_mask,
            return_dict=True,
        )
        hidden = lm_out.last_hidden_state
        # Prompt is [K visual tokens; full text]. Locate each sample's final real
        # text token rather than assuming padding side or a fixed instruction length.
        positions = torch.arange(text_attention_mask.shape[1], device=hidden.device)
        final_text = positions.expand_as(text_attention_mask).masked_fill(~text_attention_mask.bool(), -1).max(dim=1).values
        if torch.any(final_text < 0):
            raise ValueError("Every sample needs a real instruction token")
        final_prompt = dfaf_out.fused_visual_tokens.shape[1] + final_text
        batch_index = torch.arange(final_prompt.shape[0], device=final_prompt.device)
        actions = self.action_head(hidden[batch_index, final_prompt])
        return DFAVLACoreOutput(actions=actions, mvsm=mvsm_out, dfaf=dfaf_out, language_output=lm_out)
