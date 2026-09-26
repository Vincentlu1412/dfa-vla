# DFA-VLA adapter and pipeline latency

`benchmark_pipeline.py` must time a real policy adapter. It must not use a cached action, a random policy, or the public OpenVLA policy as a stand-in for DFA-VLA.

For trained DFA-VLA v11 checkpoints, use this factory:

```bash
--factory dfavla.sparse_policy:load_sparse_policy
```

The checkpoint argument must point to a self-contained adapter directory containing:

- `manifest.json`
- `sparse_adapter.pt`
- `lora_adapter/`
- `mobile_sam.pt` for DFA checkpoints with local proposal tokens

The loader verifies every file hash listed in `manifest.json` before inference. If any file is missing or changed, loading fails.

Example after the rho smoke run:

```bash
cd /workspace/DFA-VLA
source .venv/bin/activate
python scripts/benchmark_pipeline.py \
  --factory dfavla.sparse_policy:load_sparse_policy \
  --checkpoint runs/sensitivity-rho-smoke-20260925/rho-0.5/final \
  --instruction "pick up the object and place it in the target" \
  --frame runs/latency_20260925/test_frame.png \
  --out runs/latency_20260925/dfa_pipeline_rho05.json \
  --device cuda:0 \
  --repeats 30
```

This measures `reset + raw observation -> normalized LIBERO action`, including OpenVLA preprocessing, MobileSAM proposal generation, sparse prefix construction, and action decoding. It excludes simulator stepping.

## A40 fallback: CPU-offloaded MobileSAM

If A40 memory is not enough for `OpenVLA + DFA adapter + MobileSAM` on one GPU, you may run a diagnostic CPU-offload variant:

```bash
export DFAVLA_SEGMENTER_DEVICE=cpu
python scripts/benchmark_pipeline.py \
  --factory dfavla.sparse_policy:load_sparse_policy \
  --checkpoint runs/sensitivity-rho-smoke-20260925/rho-0.5/final \
  --instruction "pick up the object and place it in the target" \
  --frame runs/latency_20260925/test_frame.png \
  --out runs/latency_20260925/dfa_pipeline_rho05_cpu_sam.json \
  --device cuda:0 \
  --repeats 10
```

This keeps OpenVLA/DFA on GPU but runs MobileSAM proposal generation on CPU. Report it only as a CPU-offload diagnostic, not as the pure-GPU DFA pipeline latency.
