"""OpenVLA-compatible RLDS transform and collator for sparse SAM prefixes."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence

from .models.openvla_sparse import IGNORE_INDEX
from .proposals import ProposalBackend, masked_crops_from_records


class SparseRLDSBatchTransform:
    """Convert one OpenVLA RLDS sample and add cached/on-the-fly SAM crops."""

    def __init__(
        self,
        action_tokenizer,
        base_tokenizer,
        image_transform: Callable[[Image.Image], torch.Tensor],
        prompt_builder_fn,
        proposal_backend: ProposalBackend,
        *,
        max_proposals: int = 16,
        predict_stop_token: bool = True,
    ) -> None:
        self.action_tokenizer = action_tokenizer
        self.base_tokenizer = base_tokenizer
        self.image_transform = image_transform
        self.prompt_builder_fn = prompt_builder_fn
        self.proposal_backend = proposal_backend
        self.max_proposals = max_proposals
        self.predict_stop_token = predict_stop_token

    def __call__(self, rlds_batch: dict[str, Any]) -> dict[str, Any]:
        dataset_name = rlds_batch["dataset_name"]
        action = rlds_batch["action"][0]
        image = Image.fromarray(rlds_batch["observation"]["image_primary"][0]).convert("RGB")
        instruction = rlds_batch["task"]["language_instruction"].decode().lower()

        builder = self.prompt_builder_fn("openvla")
        conversation = [
            {"from": "human", "value": f"What action should the robot take to {instruction}?"},
            {"from": "gpt", "value": self.action_tokenizer(action)},
        ]
        for turn in conversation:
            builder.add_turn(turn["from"], turn["value"])
        input_ids = self.base_tokenizer(builder.get_prompt(), add_special_tokens=True).input_ids
        labels = list(input_ids)
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        labels = torch.tensor(labels, dtype=torch.long)
        labels[: -(len(action) + 1)] = IGNORE_INDEX
        if not self.predict_stop_token:
            labels[-1] = IGNORE_INDEX

        records = self.proposal_backend.generate(np.asarray(image, dtype=np.uint8))
        crops, proposals = masked_crops_from_records(
            image, records, max_proposals=self.max_proposals
        )
        pixel_values = self.image_transform(image)
        if crops:
            crop_pixel_values = torch.stack([self.image_transform(crop) for crop in crops])
        else:
            crop_pixel_values = pixel_values.new_empty((0, *pixel_values.shape))
        return {
            "pixel_values": pixel_values,
            "crop_pixel_values": crop_pixel_values,
            "crop_boxes": proposals.boxes[0],
            "crop_valid": proposals.valid[0],
            "input_ids": input_ids,
            "labels": labels,
            "dataset_name": dataset_name,
        }


class SparseActionCollator:
    """Right-pad action prompts and independently pad variable crop counts."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = int(pad_token_id)

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        if not samples:
            raise ValueError("Cannot collate an empty batch")
        input_ids = pad_sequence(
            [sample["input_ids"] for sample in samples],
            batch_first=True,
            padding_value=self.pad_token_id,
        )
        labels = pad_sequence(
            [sample["labels"] for sample in samples],
            batch_first=True,
            padding_value=IGNORE_INDEX,
        )
        attention_mask = input_ids.ne(self.pad_token_id)
        pixel_values = torch.stack([sample["pixel_values"] for sample in samples])

        max_crops = max(sample["crop_pixel_values"].shape[0] for sample in samples)
        crop_shape = pixel_values.shape[1:]
        crop_pixels = pixel_values.new_zeros((len(samples), max_crops, *crop_shape))
        crop_boxes = torch.zeros((len(samples), max_crops, 4), dtype=torch.float32)
        crop_valid = torch.zeros((len(samples), max_crops), dtype=torch.bool)
        for index, sample in enumerate(samples):
            count = sample["crop_pixel_values"].shape[0]
            if count:
                crop_pixels[index, :count] = sample["crop_pixel_values"]
                crop_boxes[index, :count] = sample["crop_boxes"]
                crop_valid[index, :count] = sample["crop_valid"]
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "crop_pixel_values": crop_pixels,
            "crop_boxes": crop_boxes,
            "crop_valid": crop_valid,
            "dataset_names": [sample["dataset_name"] for sample in samples],
        }
