"""Run `dfavla run` with a per-process CUDA memory cap so several evaluation shards can share one GPU.

Usage: python scripts/eval_wrap.py <memory_fraction> --scenes ... --model dfa ...
Also set TF_FORCE_GPU_ALLOW_GROWTH=true: TensorFlow (used by the official OpenVLA preprocessing)
otherwise reserves the whole GPU. DFA_PPB overrides the MobileSAM points_per_batch (batch size only).
"""
import sys
import torch

torch.cuda.set_per_process_memory_fraction(float(sys.argv[1]), 0)
sys.argv = ["dfavla", "run"] + sys.argv[2:]
from dfavla.cli import main

main()
