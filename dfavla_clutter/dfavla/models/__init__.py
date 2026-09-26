"""Corrected v10 DFA-VLA modules; see the versioned manuscript.

These modules are executable and unit-tested, but are not claimed to reproduce
an unavailable historical checkpoint.
"""

from .dfaf import DFAF, DFAFOutput, masked_mean
from .region_loss import v10_loss as dfavla_loss, region_alignment, action_head
from .mvsm import MVSM, MVSMOutput, ProposalBatch
from .policy import DFAVLACore, DFAVLACoreOutput
from .openvla_sparse import (
    OpenVLASparsePrefix,
    SparseOpenVLAOutput,
    SparsePrefixBatch,
    action_query_positions,
    candidate_target_overlap,
    configure_lora,
    selected_target_attention_mass,
)

__all__ = [
    "DFAF",
    "DFAFOutput",
    "masked_mean",
    "dfavla_loss",
    "region_alignment",
    "action_head",
    "MVSM",
    "MVSMOutput",
    "ProposalBatch",
    "DFAVLACore",
    "DFAVLACoreOutput",
    "OpenVLASparsePrefix",
    "SparseOpenVLAOutput",
    "SparsePrefixBatch",
    "action_query_positions",
    "candidate_target_overlap",
    "configure_lora",
    "selected_target_attention_mass",
]
