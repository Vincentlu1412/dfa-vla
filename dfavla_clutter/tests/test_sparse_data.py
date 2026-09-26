import numpy as np
import torch
from PIL import Image

from dfavla.proposals import CachedProposalBackend, masked_crops_from_records
from dfavla.rlds import SparseActionCollator


class CountingBackend:
    signature = "unit-test"

    def __init__(self):
        self.calls = 0

    def generate(self, image_rgb):
        self.calls += 1
        mask = np.zeros(image_rgb.shape[:2], dtype=bool)
        mask[1:4, 2:6] = True
        return [{"segmentation": mask, "predicted_iou": 0.9, "stability_score": 0.8}]


def test_cached_proposals_are_content_addressed_and_bit_exact(tmp_path):
    image = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    backend = CountingBackend()
    cached = CachedProposalBackend(backend, tmp_path)
    first = cached.generate(image)
    second = cached.generate(image.copy())
    assert backend.calls == 1
    assert np.array_equal(first[0]["segmentation"], second[0]["segmentation"])
    changed = image.copy()
    changed[0, 0, 0] += 1
    cached.generate(changed)
    assert backend.calls == 2


def test_masked_crop_uses_neutral_background_and_keeps_box():
    rgb = np.full((8, 8, 3), 200, dtype=np.uint8)
    mask = np.zeros((8, 8), dtype=bool)
    mask[1:5, 2:7] = True
    mask[2, 3] = False
    crops, proposals = masked_crops_from_records(
        Image.fromarray(rgb), [{"segmentation": mask}], max_proposals=1
    )
    crop = np.asarray(crops[0])
    assert crop.shape == (4, 5, 3)
    assert (crop[1, 1] == 127).all()
    assert torch.allclose(proposals.boxes[0, 0], torch.tensor([2 / 7, 1 / 7, 6 / 7, 4 / 7]))


def sample(length, crops):
    return {
        "input_ids": torch.arange(1, length + 1),
        "labels": torch.tensor([-100] * (length - 1) + [length]),
        "pixel_values": torch.ones(6, 4, 4),
        "crop_pixel_values": torch.ones(crops, 6, 4, 4),
        "crop_boxes": torch.rand(crops, 4),
        "crop_valid": torch.ones(crops, dtype=torch.bool),
        "dataset_name": b"demo",
    }


def test_sparse_collator_pads_text_and_crops_independently():
    batch = SparseActionCollator(0)([sample(3, 2), sample(5, 0)])
    assert batch["input_ids"].shape == (2, 5)
    assert batch["attention_mask"].tolist() == [[True, True, True, False, False], [True] * 5]
    assert batch["crop_pixel_values"].shape == (2, 2, 6, 4, 4)
    assert batch["crop_valid"].tolist() == [[True, True], [False, False]]
