#!/usr/bin/env python
"""End-to-end policy latency, head-to-head, same GPU / dtype / batch.

Establishes whether the added perception stages (segmentation proposals and
k crop encodings) cost more than the shortened prompt saves. Needs no trained
checkpoint for the backbone-only configurations, so it can run early.

What it must show, per stage:

    OpenVLA      : vision encode | LLM prefill | action decode | TOTAL
    DFA-VLA      : SAM proposals | DINOv2 global | DINOv2 crops(k) | DFAF
                 : LLM prefill   | action head  | TOTAL

The prior that motivated writing this: cutting the prompt from ~230 to ~35
tokens saves a slice of prefill, but a 7B forward is dominated by weight traffic,
not by 200 tokens of sequence. Meanwhile MVSM ADDS a SAM pass plus k crops
through a 300M DINOv2. Net latency may well be worse than OpenVLA. Measure
before writing any efficiency claim.

Usage
-----
    python scripts/bench_latency.py --config openvla   --iters 100
    python scripts/bench_latency.py --config dfa-sam   --iters 100
    python scripts/bench_latency.py --config dfa-mobile --iters 100
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from contextlib import contextmanager
from pathlib import Path

import torch


class CudaTimer:
    """cuda.Event based timing. time.time() around async CUDA work measures
    kernel-launch latency, not compute, and will happily report a 7B forward as
    0.3 ms. Do not use it here."""

    def __init__(self) -> None:
        self.records: dict[str, list[float]] = {}

    @contextmanager
    def stage(self, name: str):
        if not torch.cuda.is_available():
            t0 = time.perf_counter()
            yield
            self.records.setdefault(name, []).append(
                (time.perf_counter() - t0) * 1e3)
            return

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        yield
        end.record()
        torch.cuda.synchronize()
        self.records.setdefault(name, []).append(start.elapsed_time(end))

    def summary(self, drop_warmup: int = 0) -> dict[str, dict[str, float]]:
        out = {}
        for name, xs in self.records.items():
            xs = xs[drop_warmup:]
            if not xs:
                continue
            xs_sorted = sorted(xs)
            out[name] = {
                "mean_ms": statistics.fmean(xs),
                "median_ms": statistics.median(xs),
                "p95_ms": xs_sorted[int(0.95 * (len(xs_sorted) - 1))],
                "std_ms": statistics.pstdev(xs) if len(xs) > 1 else 0.0,
                "n": len(xs),
            }
        return out


def build_policy(config: str, device: str, dtype: torch.dtype):
    """Return an object with .step(obs) -> action, instrumented via `timer`.

    TODO(you): wire this to the real checkpoints. Left explicit rather than
    faked, because a latency number from a mock model is worth nothing and this
    file's entire purpose is to produce a number you can defend.

      openvla     -> OpenVLA 7B, official checkpoint, discrete action tokens
      dfa-sam     -> MVSM(SAM ViT-H) + DFAF(K) + Llama-2-7B + continuous head
      dfa-mobile  -> same with MobileSAM proposals
    """
    raise NotImplementedError(
        f"Wire up config={config!r} against your checkpoints. Left explicit "
        "rather than mocked: a latency number from a stand-in model is worth "
        "nothing, and producing a defensible one is this script's only job."
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True,
                    choices=["openvla", "dfa-sam", "dfa-mobile"])
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--batch", type=int, default=1,
                    help="Control loops run at batch 1. Benchmarking at batch 8 "
                         "and reporting it as policy latency is a common and "
                         "indefensible inflation -- keep this at 1.")
    ap.add_argument("--dtype", default="bf16", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("runs/e3_latency"))
    args = ap.parse_args()

    dtype = {"fp32": torch.float32, "fp16": torch.float16,
             "bf16": torch.bfloat16}[args.dtype]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        gpu = torch.cuda.get_device_name(0)
    else:
        gpu = "cpu (results NOT reportable)"

    timer = CudaTimer()
    policy = build_policy(args.config, device, dtype)

    obs = policy.dummy_obs(batch=args.batch)     # (B,3,224,224) + instruction

    for _ in range(args.warmup):
        policy.step(obs, timer=None)
    if device == "cuda":
        torch.cuda.synchronize()

    for _ in range(args.iters):
        with timer.stage("total"):
            policy.step(obs, timer=timer)

    result = {
        "config": args.config,
        "gpu": gpu,
        "dtype": args.dtype,
        "batch": args.batch,
        "topk": args.topk,
        "iters": args.iters,
        "stages": timer.summary(),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.config}_{args.dtype}_b{args.batch}.json"
    path.write_text(json.dumps(result, indent=2))

    print(f"\n{args.config}  |  {gpu}  |  {args.dtype}  |  batch={args.batch}")
    print("-" * 66)
    for name, s in sorted(result["stages"].items(),
                          key=lambda kv: -kv[1]["mean_ms"]):
        print(f"  {name:<28} {s['mean_ms']:8.2f} ms  "
              f"(p95 {s['p95_ms']:7.2f}, sd {s['std_ms']:5.2f})")
    print(f"\nwrote {path}")
    print("\nReminder: report the TOTAL including proposals somewhere. If you "
          "report the async-decoupled loop only, you must also report the "
          "measured keyframe rate and the success cost of stale masks.")


if __name__ == "__main__":
    main()
