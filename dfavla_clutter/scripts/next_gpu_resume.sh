#!/usr/bin/env bash
set -euo pipefail

cd /workspace/DFA-VLA
source .venv/bin/activate

export HF_HOME=${HF_HOME:-/workspace/hf-cache}
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export MPLBACKEND=${MPLBACKEND:-Agg}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export TF_CPP_MIN_LOG_LEVEL=${TF_CPP_MIN_LOG_LEVEL:-2}
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=${PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION:-python}

mkdir -p validation runs/latency_20260925 runs/logs

python scripts/summarize_artifacts.py --runs runs --out validation/artifact_summary_remote.md
python scripts/audit_manifests.py --root runs --out validation/manifest_audit_remote.md

if [ -d runs/sensitivity-rho-smoke-20260925/rho-0.5/final ] && [ ! -f runs/latency_20260925/dfa_pipeline_rho05.json ]; then
  python scripts/benchmark_pipeline.py \
    --factory dfavla.sparse_policy:load_sparse_policy \
    --checkpoint runs/sensitivity-rho-smoke-20260925/rho-0.5/final \
    --instruction "pick up the object and place it in the target" \
    --frame runs/latency_20260925/test_frame.png \
    --out runs/latency_20260925/dfa_pipeline_rho05.json \
    --device cuda:0 \
    --repeats 30
fi

python scripts/summarize_artifacts.py --runs runs --out validation/artifact_summary_remote_after_pipeline.md
