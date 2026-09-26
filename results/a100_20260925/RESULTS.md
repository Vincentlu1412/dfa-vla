# A100 pilot results (LIBERO-Spatial clutter, 2026-09-25)

Protocol: tasks 0-3, 2 episodes per task and distractor level (0/3/5/8), eval seed 7, 220-step horizon
-> 32 paired scenes per policy. One training seed. Raw per-episode records are in the `summary_*.json` files.

| Policy | d0 | d3 | d5 | d8 | Total |
|---|---|---|---|---|---|
| Published OpenVLA (`summary_tf_openvla.json`) | 7/8 | 5/8 | 6/8 | 4/8 | 22/32 |
| LoRA dense, all 256 tokens (`summary_dense1000.json`) | 7/8 | 7/8 | 6/8 | 6/8 | 26/32 |
| LoRA sparse_global, top-K=5 of 256 global tokens, no SAM (`summary_sg1000.json`) | 0/8 | 1/8 | 2/8 | 0/8 | 3/32 |

Published OpenVLA on all 10 tasks: 58/80 (`summary_tf_openvla_all10.json`).

## Notes
- `dense1000` is the LoRA **dense control** (no sparsification, no SAM crops). It is NOT the DFA-VLA model.
- Dense vs. published OpenVLA: 26/32 vs. 22/32, exact McNemar p = 0.29 (not significant).
- The DFA-VLA (global + MobileSAM local tokens) 1000-step run was interrupted by a pod restart and has no result.
- Latency (A100): MobileSAM automatic mask generator 300.8 ms; full pipeline median 3305 ms
  (`mobile_sam_a100.json`, `dfa_pipeline_rho05_a100.json`). SAM ViT-H was measured on A40 only (827.1 ms).
- No real-robot data and no mask/contrastive loss exist in this code base.
