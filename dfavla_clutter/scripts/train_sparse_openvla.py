"""Fine-tune matched OpenVLA controls and DFA-VLA on an RLDS LIBERO suite.

This script starts from the suite-specific public OpenVLA checkpoint, freezes
its vision encoder/projector, adds q/v LoRA to the causal decoder, and trains
with OpenVLA's original action-token objective.  Three variants share the same
loop:

* dense:          all 256 global tokens, no SAM, gate=1
* sparse_global:  Top-K global tokens, no SAM
* dfa:            Top-K over global tokens plus MobileSAM crop tokens
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VENDOR_OPENVLA = PROJECT_ROOT / "vendor" / "openvla"
if VENDOR_OPENVLA.exists():
    sys.path.insert(0, str(VENDOR_OPENVLA))

from dfavla.core import file_hash, write_json
from dfavla.diagnostics import parameter_audit
from dfavla.models.openvla_sparse import OpenVLASparsePrefix, configure_lora
from dfavla.proposals import CachedProposalBackend, SAMAutomaticProposalBackend
from dfavla.rlds import SparseActionCollator, SparseRLDSBatchTransform


class NullProposalBackend:
    signature = "no-proposals"

    def generate(self, _image_rgb):
        return []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["dense", "sparse_global", "dfa"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mobile-sam-checkpoint", type=Path)
    parser.add_argument("--proposal-cache", type=Path, default=Path("/workspace/proposal-cache"))
    parser.add_argument("--max-proposals", type=int, default=16)
    parser.add_argument("--crop-encode-chunk-size", type=int, default=8)
    parser.add_argument(
        "--top-k",
        type=lambda value: None if value.lower() == "all" else int(value),
        default=5,
        help="positive integer or 'all'",
    )
    parser.add_argument("--rho", type=float, default=0.9)
    parser.add_argument("--lambda-gate", type=float, default=0.01)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accumulation", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--shuffle-buffer", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def trainable_state(model: OpenVLASparsePrefix) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
        if not name.startswith("base_model.")
    }


def save_adapter(
    model: OpenVLASparsePrefix,
    output_dir: Path,
    *,
    args: argparse.Namespace,
    optimizer_step: int,
    audit: dict,
    include_segmenter: bool = False,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    sparse_path = output_dir / "sparse_adapter.pt"
    torch.save(trainable_state(model), sparse_path)
    lora_dir = output_dir / "lora_adapter"
    model.base_model.language_model.save_pretrained(lora_dir)
    files = {"sparse_adapter.pt": file_hash(sparse_path)}
    for path in sorted(lora_dir.rglob("*")):
        if path.is_file():
            files[path.relative_to(output_dir).as_posix()] = file_hash(path)
    segmentation = None
    if include_segmenter and args.variant == "dfa":
        segmenter_path = output_dir / "mobile_sam.pt"
        shutil.copy2(args.mobile_sam_checkpoint, segmenter_path)
        files[segmenter_path.name] = file_hash(segmenter_path)
        segmentation = {
            "backend": "mobile",
            "checkpoint": segmenter_path.name,
            "points_per_side": 16,
            "points_per_batch": 64,
            "crop_n_layers": 0,
        }
    manifest = {
        "method": "DFA-VLA-v11-openvla-prefix",
        "variant": args.variant,
        "base_checkpoint": args.checkpoint,
        "base_revision": args.revision,
        "dataset_name": args.dataset_name,
        "action_convention": "openvla_action_tokens_then_libero_gripper_conversion",
        "preprocessing": {
            "global": "public OpenVLA image processor",
            "local": "MobileSAM AMG, neutral-background masked bbox crop, public OpenVLA image processor",
            "max_proposals": args.max_proposals if args.variant == "dfa" else 0,
            "crop_encode_chunk_size": args.crop_encode_chunk_size,
        },
        "segmentation": segmentation,
        "method_config": {
            "top_k": None if args.variant == "dense" else args.top_k,
            "rho": args.rho,
            "lambda_gate": 0.0 if args.variant == "dense" else args.lambda_gate,
            "gate_mode": "ones" if args.variant == "dense" else "learned",
            "score": "signed cosine of pretrained OpenVLA projected vision and input text embeddings",
            "insertion": "after BOS, matching public OpenVLA",
        },
        "training": {
            "optimizer": "AdamW",
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "micro_batch_size": args.batch_size,
            "gradient_accumulation": args.grad_accumulation,
            "effective_batch_size": args.batch_size * args.grad_accumulation,
            "optimizer_steps": optimizer_step,
            "seed": args.seed,
            "dtype": "bfloat16",
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "lora_targets": ["q_proj", "v_proj"],
        },
        "parameter_audit": audit,
        "files": files,
    }
    write_json(output_dir / "manifest.json", manifest)


def main() -> None:
    args = parse_args()
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite {args.out}")
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        raise ValueError("--revision must be a full 40-character Hugging Face commit SHA")
    if args.variant == "dfa" and not args.mobile_sam_checkpoint:
        raise ValueError("DFA training requires --mobile-sam-checkpoint")
    if args.top_k is not None and args.top_k <= 0:
        raise ValueError("--top-k must be positive or 'all'")
    if args.max_steps <= 0 or args.grad_accumulation <= 0 or args.batch_size <= 0:
        raise ValueError("Training sizes must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("Sparse OpenVLA training requires CUDA")
    seed_everything(args.seed)

    from transformers import AutoModelForVision2Seq, AutoProcessor
    from prismatic.models.backbones.llm.prompting import PurePromptBuilder
    from prismatic.vla.action_tokenizer import ActionTokenizer
    from prismatic.vla.datasets import RLDSDataset

    processor = AutoProcessor.from_pretrained(
        args.checkpoint, revision=args.revision, trust_remote_code=True
    )
    base = AutoModelForVision2Seq.from_pretrained(
        args.checkpoint,
        revision=args.revision,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).to(args.device)
    model = OpenVLASparsePrefix(
        base,
        top_k=None if args.variant == "dense" else args.top_k,
        rho=args.rho,
        lambda_gate=0.0 if args.variant == "dense" else args.lambda_gate,
        gate_mode="ones" if args.variant == "dense" else "learned",
        crop_encode_chunk_size=args.crop_encode_chunk_size,
    ).to(args.device)
    configure_lora(
        model,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        target_modules=("q_proj", "v_proj"),
    )
    if hasattr(model.base_model.language_model, 'enable_input_require_grads'):
        model.base_model.language_model.enable_input_require_grads()
    if hasattr(model.base_model.language_model, 'gradient_checkpointing_enable'):
        model.base_model.language_model.gradient_checkpointing_enable()
    model.base_model.vision_backbone.eval()
    model.base_model.projector.eval()

    if args.variant == "dfa":
        raw_backend = SAMAutomaticProposalBackend(
            "mobile", args.mobile_sam_checkpoint, device=args.device
        )
        proposal_backend = CachedProposalBackend(raw_backend, args.proposal_cache)
    else:
        proposal_backend = NullProposalBackend()
    transform = SparseRLDSBatchTransform(
        ActionTokenizer(processor.tokenizer),
        processor.tokenizer,
        processor.image_processor.apply_transform,
        PurePromptBuilder,
        proposal_backend,
        max_proposals=args.max_proposals if args.variant == "dfa" else 0,
    )
    dataset = RLDSDataset(
        args.data_root,
        args.dataset_name,
        transform,
        resize_resolution=tuple(base.config.image_sizes),
        shuffle_buffer_size=args.shuffle_buffer,
        image_aug=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        collate_fn=SparseActionCollator(processor.tokenizer.pad_token_id),
        num_workers=0,
    )
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    audit = parameter_audit(model)
    optimizer = AdamW(trainable, lr=args.learning_rate, weight_decay=args.weight_decay)

    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "run_config.json", vars(args) | {"out": str(args.out), "data_root": str(args.data_root), "proposal_cache": str(args.proposal_cache), "mobile_sam_checkpoint": str(args.mobile_sam_checkpoint) if args.mobile_sam_checkpoint else None})
    log_path = args.out / "train.jsonl"
    optimizer.zero_grad(set_to_none=True)
    optimizer_step = 0
    micro_step = 0
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log_stream:
        for batch in loader:
            model.train()
            model.base_model.vision_backbone.eval()
            model.base_model.projector.eval()
            tensor_batch = {
                key: value.to(args.device, non_blocking=True)
                for key, value in batch.items()
                if isinstance(value, torch.Tensor)
            }
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(**tensor_batch)
                normalized_loss = output.loss / args.grad_accumulation
            if not torch.isfinite(output.loss):
                raise FloatingPointError("Non-finite training loss")
            normalized_loss.backward()
            micro_step += 1
            if micro_step % args.grad_accumulation:
                continue
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_step += 1
            shifted_labels = output.prefix.labels[:, 1:]
            predictions = output.language_output.logits[:, :-1].argmax(dim=-1)
            valid = shifted_labels.ne(-100)
            accuracy = ((predictions == shifted_labels) & valid).sum() / valid.sum().clamp_min(1)
            record = {
                "optimizer_step": optimizer_step,
                "micro_step": micro_step,
                "loss": float(output.loss.detach()),
                "action_loss": float(output.action_loss.detach()),
                "gate_loss": float(output.gate_loss.detach()),
                "action_token_accuracy": float(accuracy.detach()),
                "grad_norm": float(grad_norm),
                "elapsed_seconds": time.perf_counter() - started,
                "cuda_peak_bytes": torch.cuda.max_memory_allocated(),
            }
            log_stream.write(json.dumps(record, sort_keys=True) + "\n")
            log_stream.flush()
            print(json.dumps(record, sort_keys=True), flush=True)
            if args.save_every and optimizer_step % args.save_every == 0 and optimizer_step < args.max_steps:
                save_adapter(
                    model,
                    args.out / "checkpoints" / f"step-{optimizer_step:06d}",
                    args=args,
                    optimizer_step=optimizer_step,
                    audit=audit,
                )
            if optimizer_step >= args.max_steps:
                break
    save_adapter(
        model,
        args.out / "final",
        args=args,
        optimizer_step=optimizer_step,
        audit=audit,
        include_segmenter=True,
    )
    write_json(
        args.out / "completed.json",
        {
            "optimizer_steps": optimizer_step,
            "micro_steps": micro_step,
            "elapsed_seconds": time.perf_counter() - started,
            "cuda_peak_bytes": torch.cuda.max_memory_allocated(),
        },
    )


if __name__ == "__main__":
    main()

