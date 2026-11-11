# Reproducing the follow-up simulation

The follow-up evaluates the dense, sparse-global, and DFA-VLA policies at their 1,000- and 10,000-optimizer-step snapshots on one shared, reconstructed 32-scene plan. Each policy was trained with seed 0. Four tasks and two initial states per task give eight blocks, each evaluated with 0, 3, 5, and 8 added, anchored, collidable distractors. Each episode allows 220 control actions after ten settling actions. The original Table 1 scene manifest remains unavailable.

The expected final evidence contains six complete policy runs and 192 verified saved-action replays. Current progress is recorded in `simulation-audit.json` and the remote replay report. A complete evidence bundle is being prepared after replay verification.

## Verify the downloaded evidence

1. Compare the complete bundle's size and SHA-256 with `dfa-rebuttal-complete-evidence.json` before extracting it.
2. Extract the bundle into `outputs/evidence/`. The `preflight-results`, `experiment-control`, and `rebuttal-eval` folders should sit directly beneath that directory.
3. Run `analyze_experiments.py` from its supplied `outputs` directory. The script checks scene and action hashes, episode coverage and journals, checkpoint manifests, training data-order chains, source-code manifests, recorded frames, and timing arrays. It writes the count table, audit report, and figures.
4. Inspect `rebuttal-eval/replay-verification-v2/replay-run.json` and each episode's `replay.json`. Completion requires status `complete`, 192 verified episodes, and matching scene IDs, original episode hashes, actions, initial frames, and success outcomes.

The figure-generation environment used NumPy 2.5.4, Matplotlib 3.11.2, and Pillow 13.0.0. The policy evaluation environment is recorded in `rebuttal-eval/evaluation-environment-freeze.txt`.

## Recorded policy environment

The measurements use an NVIDIA A40, Python 3.11.18, PyTorch 2.2.0 with CUDA 12.1, robosuite 1.4.0, MuJoCo 3.1.6, and LIBERO commit `8f1084e3132a39270c3a13ebe37270a43ece2a01`. The evaluation source files are under `experiment-control/source`. Setup commands and bootstrap logs are included in the evidence bundle.

The OpenVLA weights use `openvla/openvla-7b-finetuned-libero-spatial` at revision `962318cec55ac10993ff0f5f43eda9a270b4c873`. Hugging Face model code uses `openvla/openvla-7b` at revision `47a0ec7fc4ec123775a391911046cf33cf9ed83f`. The evaluation processes use `HF_HUB_OFFLINE=1`, with both cached `main` references pointing to those exact revisions. The live cache's eight Python source files match the archived training model-code hashes. Their provenance and cached references are recorded in `rebuttal-eval/model-code-provenance.json`.

Prepare these pinned caches and the archived evaluation environment before running a new policy evaluation. The raw OpenVLA base weights can be obtained from their pinned public checkpoint. Adapter weights, MobileSAM weights, manifests, and training logs are included under `preflight-results`.

## Repeat the policy evaluations

Use a fresh output directory for each rerun. The existing CLI creates immutable run directories and checks the prepared scene files and LIBERO revision.

The following commands assume the recorded evaluation environment and caches are ready, with the variables set to the unpacked evidence, LIBERO checkout, and a fresh rerun location.

```bash
export DFA_EVIDENCE=/path/to/unpacked-evidence
export DFA_LIBERO=/path/to/pinned-LIBERO
export DFA_RERUN=/path/to/new-rerun
export PYTHONPATH="$DFA_EVIDENCE/experiment-control/source"
export MUJOCO_GL=egl
export HF_HUB_OFFLINE=1
ulimit -n 65536

mkdir "$DFA_RERUN"
cp -a "$DFA_EVIDENCE/rebuttal-eval/reconstructed-table1-scenes-v2" "$DFA_RERUN/"

for variant in dense sparse_global dfa; do
  python -m dfavla.cli run \
    --scenes "$DFA_RERUN/reconstructed-table1-scenes-v2" \
    --libero "$DFA_LIBERO" \
    --model dfa \
    --factory dfavla.sparse_policy:load_sparse_policy \
    --checkpoint "$DFA_EVIDENCE/preflight-results/$variant/final" \
    --out "$DFA_RERUN/reconstructed-$variant"
done

for variant in dense sparse_global dfa; do
  checkpoint="$DFA_EVIDENCE/preflight-results/$variant/checkpoints/step-001000"
  if [ "$variant" = dfa ]; then
    checkpoint="$DFA_EVIDENCE/preflight-results/dfa/evaluation-checkpoints/step-001000"
  fi
  python -m dfavla.cli run \
    --scenes "$DFA_RERUN/reconstructed-table1-scenes-v2" \
    --libero "$DFA_LIBERO" \
    --model dfa \
    --factory dfavla.sparse_policy:load_sparse_policy \
    --checkpoint "$checkpoint" \
    --out "$DFA_RERUN/reconstructed-1k-$variant"
done
```

All three policy variants use the adapter loader's `--model dfa` entry point. The checkpoint manifest's `variant` field identifies the actual policy. Sparse-global and DFA-VLA both retain five tokens and use learned gates with the same regularizer. DFA-VLA adds segmentation-derived local candidates to the global candidate pool.

### DFA intermediate-checkpoint packaging

The training writer omits segmenter packaging from intermediate snapshots. A DFA 1,000-step evaluation checkpoint is therefore materialized under `preflight-results/dfa/evaluation-checkpoints/step-001000`. It combines the original 1,000-step adapter files with the final checkpoint's verified MobileSAM file and matching segmentation specification. The original adapter files retain their hashes. `evaluation-materialization.json` records the original manifest hash, adapter file hashes, segmenter source hash, and derived manifest hash.

The initial `reconstructed-1k-dfa-without-segmenter` run used global-only inference on DFA-trained weights and is excluded from the budget comparison. Its original files are retained. The audit rejects DFA runs with missing segmentation, and the corrected canonical `reconstructed-1k-dfa` run uses the materialized checkpoint. The partial `replay-verification-v1` run is marked superseded.

After the six runs finish, replay their saved actions using the supplied helper.

```bash
python "$DFA_EVIDENCE/rebuttal-eval/replay_saved_actions.py" \
  --root "$DFA_RERUN" \
  --libero "$DFA_LIBERO" \
  --out "$DFA_RERUN/replay-verification-v2"
```

The replay helper checks the original action hashes, restores each scene, repeats settling, checks initial image hashes, detects premature termination, compares final success, and checks original terminal image hashes where available. It saves replay frames and provenance in the new replay directory. The initial rollout logs supply measured policy latency. Replay frames supply the documented illustrations and outcome verification.

## Interpretation

Report exact counts by clutter level and paired discordant counts. The four clutter conditions reuse each of the eight task/initial-state blocks. The experiment has one training seed. The new 1,000-step snapshots and new 10,000-step snapshots support the matched budget comparison on these scenes. Original Table 1 scores retain their historical provenance.

The full-policy timing boundary includes preprocessing, segmentation and crop encoding when enabled, synchronized inference, decoding, and action validation. `control_ms` additionally includes the simulator step. Episode setup, settling, frame writing, and the explicit success check fall outside these intervals. The latency figure reports the complete 10,000-step runs on the shared A40. Pooled timing and first-step-excluded sensitivity summaries are supplied in `simulation-audit.json`.


## Inspect the selection mechanism

`diagnose_token_selection.py` loads the same 10,000-step DFA checkpoint and calls the policy's normal prediction method on all 32 restored initial observations. It verifies the initial frame and first predicted action against the stored rollout, then records actual selected token types, gate values, local candidate ranks, and top-K ranking counts. Its output includes native preprocessed inputs and separately annotated selection views. Counts at K = 16, 32, and 64 describe the candidate ranking. Their closed-loop success remains unmeasured. Run this diagnostic after timed measurements finish.

```bash
python "$DFA_EVIDENCE/rebuttal-eval/diagnose_token_selection.py" \
  --root "$DFA_RERUN" \
  --checkpoint "$DFA_EVIDENCE/preflight-results/dfa/final" \
  --libero "$DFA_LIBERO" \
  --out "$DFA_RERUN/token-selection-diagnostic-10k"
```


## Resume an interrupted DFA 1,000-step evaluation

The recorded recovery uses `resume_policy_evaluation.py` in the archived Linux environment. It raises the file-descriptor limit to 65,536, validates the original completed action and frame records and their journal, preserves completed episode files, and runs the remaining scenes through the recorded policy and control protocol. The new run records source episode hashes and the recovery-script hash. Use a fresh output directory.

```bash
python "$DFA_EVIDENCE/rebuttal-eval/resume_policy_evaluation.py" \
  --scenes "$DFA_RERUN/reconstructed-table1-scenes-v2" \
  --libero "$DFA_LIBERO" \
  --checkpoint "$DFA_EVIDENCE/preflight-results/dfa/evaluation-checkpoints/step-001000" \
  --previous /path/to/interrupted-run \
  --out /path/to/fresh-recovered-run
```

The actual recovered canonical run preserves ten completed episodes and executes 22 remaining episodes. The old partial run and failed-launch logs remain in the complete evidence archive. The final audit checks the recovered run's original episode hashes and its full 32-scene coverage.
