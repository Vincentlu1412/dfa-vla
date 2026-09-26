"""Simulator-ready policy loader for trained DFA-VLA v11 checkpoints."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .adapters import preprocess_openvla
from .core import checked_action, file_hash, read_json
from .models.openvla_sparse import OpenVLASparsePrefix
from .proposals import SAMAutomaticProposalBackend, prepare_sparse_pixels


class NullProposalBackend:
    def generate(self, _image_rgb):
        return []


def _verify_checkpoint(checkpoint: Path) -> dict:
    manifest = read_json(checkpoint / "manifest.json")
    if not str(manifest.get("method", "")).startswith("DFA-VLA-v11"):
        raise ValueError("Checkpoint is not a DFA-VLA v11 sparse-prefix adapter")
    for relative, expected in manifest.get("files", {}).items():
        if file_hash(checkpoint / relative) != expected:
            raise ValueError(f"Checkpoint hash mismatch: {relative}")
    return manifest


class SparseOpenVLAPolicy:
    """Load a self-contained adapter checkpoint and emit LIBERO actions."""

    def __init__(self, checkpoint: str | Path, device: str = "cuda:0") -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForVision2Seq, AutoProcessor

        self.checkpoint = Path(checkpoint)
        self.manifest = _verify_checkpoint(self.checkpoint)
        self.device = device
        base_name = self.manifest["base_checkpoint"]
        revision = self.manifest["base_revision"]
        self.processor = AutoProcessor.from_pretrained(
            base_name, revision=revision, trust_remote_code=True
        )
        base = AutoModelForVision2Seq.from_pretrained(
            base_name,
            revision=revision,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        ).to(device)
        base.language_model = PeftModel.from_pretrained(
            base.language_model, self.checkpoint / "lora_adapter"
        )
        method = self.manifest["method_config"]
        self.model = OpenVLASparsePrefix(
            base,
            top_k=method["top_k"],
            rho=method["rho"],
            lambda_gate=method["lambda_gate"],
            gate_mode=method["gate_mode"],
            crop_encode_chunk_size=self.manifest["preprocessing"].get("crop_encode_chunk_size", 8),
        ).to(device)
        state = torch.load(
            self.checkpoint / "sparse_adapter.pt", map_location="cpu", weights_only=True
        )
        result = self.model.load_state_dict(state, strict=False)
        if result.unexpected_keys:
            raise ValueError(f"Unexpected sparse adapter tensors: {result.unexpected_keys}")
        missing_sparse = [
            key for key in state if key in result.missing_keys
        ]
        if missing_sparse:
            raise ValueError(f"Sparse adapter tensors were not loaded: {missing_sparse}")
        self.model.requires_grad_(False).eval()

        segmentation = self.manifest.get("segmentation")
        if segmentation:
            segmenter_device = os.environ.get("DFAVLA_SEGMENTER_DEVICE", device)
            self.proposal_backend = SAMAutomaticProposalBackend(
                segmentation["backend"],
                self.checkpoint / segmentation["checkpoint"],
                device=segmenter_device,
                points_per_side=segmentation["points_per_side"],
                points_per_batch=int(__import__("os").environ.get("DFA_PPB", segmentation["points_per_batch"])),
            )
        else:
            self.proposal_backend = NullProposalBackend()
        self.max_proposals = int(self.manifest["preprocessing"]["max_proposals"])
        self.unnorm_key = self.manifest["dataset_name"].removesuffix("_no_noops")
        if self.unnorm_key not in base.norm_stats:
            self.unnorm_key = self.manifest["dataset_name"]
        if self.unnorm_key not in base.norm_stats:
            raise ValueError(f"Base checkpoint lacks action statistics for {self.manifest['dataset_name']}")

    def reset(self, seed: int, instruction: str) -> None:
        self.seed = int(seed)
        self.instruction = instruction

    def predict(self, observation: dict) -> np.ndarray:
        import torch

        image = preprocess_openvla(observation["agentview_image"])
        prompt = f"In: What action should the robot take to {self.instruction.lower()}?\nOut:"
        text = self.processor.tokenizer(prompt, return_tensors="pt")
        input_ids = text.input_ids
        attention_mask = text.attention_mask
        # Match the public OpenVLA predict_action wrapper's empty token.
        if not torch.all(input_ids[:, -1] == 29871):
            empty = torch.tensor([[29871]], dtype=input_ids.dtype)
            input_ids = torch.cat((input_ids, empty), dim=1)
            attention_mask = torch.cat((attention_mask, torch.ones_like(empty)), dim=1)
        pixels = prepare_sparse_pixels(
            image,
            self.processor.image_processor,
            self.proposal_backend,
            max_proposals=self.max_proposals,
        )
        tensor_inputs = {
            "input_ids": input_ids.to(self.device),
            "attention_mask": attention_mask.to(self.device),
            **{
                key: value.to(self.device, dtype=torch.bfloat16)
                if key in {"pixel_values", "crop_pixel_values", "crop_boxes"}
                else value.to(self.device)
                for key, value in pixels.items()
            },
        }
        token_ids, _ = self.model.generate_action_token_ids(
            **tensor_inputs, unnorm_key=self.unnorm_key
        )
        action = np.asarray(self.model.decode_action_ids(token_ids, self.unnorm_key)).copy()
        action[-1] = -np.sign(2 * action[-1] - 1)
        return checked_action(action)


def load_sparse_policy(checkpoint: str, device: str):
    return SparseOpenVLAPolicy(checkpoint, device=device)
