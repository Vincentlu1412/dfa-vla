# DFA-VLA

Instruction-conditioned, object-centric visual grounding for Vision-Language-Action
policies, evaluated on LIBERO under controlled visual clutter.

SAM proposes class-agnostic regions; each is re-encoded at full resolution by a
shared DINOv2; a learned instruction query selects the few that the task
actually needs. The global scene representation is never filtered — selection
applies only to the proposal stream.

See [`docs/method.md`](docs/method.md) for the design and the rationale behind
each choice.

> **Status: implementation only.** No experimental results are published in this
> repository yet. Numbers will be added here as runs complete, each with the
> configuration and log directory that produced it.

## Install

```bash
git clone <this repo> && cd dfa-vla
bash setup.sh                      # or: pip install -e ".[dev]"
```

`setup.sh` installs the package plus LIBERO and the VLA backbone, and checks
that headless rendering works. Requirements: Linux, CUDA 12.x, and a GPU with
≥48 GB for fine-tuning (evaluation runs comfortably on 24 GB).

**Headless rendering.** MuJoCo defaults to GLFW, which has no display in a
container. Set these before any evaluation:

```bash
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
```

`setup.sh` writes them into the environment and runs a render check. If that
check fails, fix it before running rollouts — every episode will otherwise fail
for reasons unrelated to the policy.

## Quick check

```bash
PYTHONPATH=. python tests/test_smoke.py
```

Shape and gradient tests on CPU with tiny dimensions; no checkpoints required.
The gradient tests are the important ones: a selector that silently receives no
gradient still trains without error and still produces a policy that prunes at
random, and no success-rate table will reveal it.

## Layout

| Path | Contents |
|---|---|
| `dfa_vla/mvsm.py` | Global grid + proposal crop re-encoding |
| `dfa_vla/dfaf.py` | Text query pooling, bilinear scorer, top-M selection, gate |
| `dfa_vla/losses.py` | Action L1, InfoNCE alignment, gate BCE, gate metrics |
| `scripts/make_libero_clutter.py` | LIBERO-Clutter suite generation |
| `scripts/bench_latency.py` | Per-stage policy latency, CUDA-event timed |
| `tests/test_smoke.py` | Shape and gradient tests |

## LIBERO-Clutter

`scripts/make_libero_clutter.py` procedurally injects distractor objects into
LIBERO scenes at controlled counts, and emits a manifest of
(task, distractor set, pose, seed) so the suite is reproducible from the
manifest alone.

Two protocol points that materially affect results:

- Every generated scene is validated by replaying the ground-truth demonstration
  in it. Scenes where the demonstration itself fails are dropped — without this,
  a measured "robustness drop" partly measures scenes that became unsolvable.
- The reported quantity is degradation relative to each policy's own
  zero-distractor rate, not raw success. Comparing raw success at high clutter
  confounds robustness with base task skill.

## Benchmarking latency

```bash
python scripts/bench_latency.py --config <name> --iters 100 --batch 1
```

Timed with `torch.cuda.Event` and explicit synchronization. Wrapping async CUDA
work in `time.time()` measures kernel-launch overhead and will report a 7B
forward pass as a fraction of a millisecond.

Keep `--batch 1`: a control loop runs one observation at a time, and throughput
measured at larger batch is not policy latency. Compare configurations only
within a single session on one machine, and state the GPU model in any reported
figure.

## License

MIT. See [LICENSE](LICENSE).

## Clutter pilot code and results (2026-09)
- `dfavla_clutter/`: current adapter, training, clutter-evaluation and latency code (package `dfavla`).
- `results/a100_20260925/`: raw A100 evaluation records and `RESULTS.md` (honest summary; DFA-VLA run incomplete).
