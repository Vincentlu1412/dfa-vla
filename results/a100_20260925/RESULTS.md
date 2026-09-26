# A100 pilot results (LIBERO-Spatial clutter, 2026-09-25)

Protocol: tasks 0-3, 2 episodes per task and distractor level (0/3/5/8), eval seed 7, 220-step horizon
-> 32 paired scenes per policy. One training seed. Raw per-episode records are in the `summary_*.json` files.

| Policy | d0 | d3 | d5 | d8 | Total |
|---|---|---|---|---|---|
| Published OpenVLA (`summary_tf_openvla.json`) | 7/8 | 5/8 | 6/8 | 4/8 | 22/32 |
| LoRA dense, all 256 tokens (`summary_dense1000.json`) | 7/8 | 7/8 | 6/8 | 6/8 | 26/32 |
| LoRA sparse_global, top-K=5 of 256 global tokens, no SAM (`summary_sg1000.json`) | 0/8 | 1/8 | 2/8 | 0/8 | 3/32 |
| DFA-VLA, top-K=5 of global + MobileSAM local candidates, 1000 steps (`summary_dfa1000.json`) | 1/8 | 0/8 | 0/8 | 0/8 | 1/32 |

Published OpenVLA on all 10 tasks: 58/80 (`summary_tf_openvla_all10.json`).

## Notes
- `dense1000` is the LoRA **dense control** (no sparsification, no SAM crops). It is NOT the DFA-VLA model.
- Dense vs. published OpenVLA: 26/32 vs. 22/32, exact McNemar p = 0.29 (not significant).
- DFA-VLA 1000-step run (`dfa1000_train/`): 1/32 (3.1%, Wilson 95% CI [0.6%, 15.7%]); the only success is a zero-distractor scene.
  Exact McNemar on the 32 paired scenes: vs. published OpenVLA p = 9.5e-7 (0 vs. 21 discordant), vs. dense p = 6.0e-8 (0 vs. 25), vs. sparse_global p = 0.62 (1 vs. 3).
  One training seed, 1000 optimizer steps; whether the collapse persists at longer schedules was not tested.
- Latency (A100): MobileSAM automatic mask generator 300.8 ms; full pipeline median 3305 ms
  (`mobile_sam_a100.json`, `dfa_pipeline_rho05_a100.json`). SAM ViT-H was measured on A40 only (827.1 ms).
- No real-robot data and no mask/contrastive loss exist in this code base.
