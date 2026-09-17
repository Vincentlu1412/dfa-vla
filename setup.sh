#!/usr/bin/env bash
# Environment setup. Works on any Linux host or container with an NVIDIA GPU.
#
#   bash setup.sh                 # install into the active environment
#   SKIP_DEPS=1 bash setup.sh     # skip apt (no root / already provisioned)
#
# Installs system libraries for headless MuJoCo rendering, this package, LIBERO
# and the VLA backbone, then verifies that a render actually succeeds.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPS_DIR="${DEPS_DIR:-$ROOT/third_party}"

log() { printf '\n==> %s\n' "$*"; }

# --------------------------------------------------------------- system libs
if [ "${SKIP_DEPS:-0}" != "1" ]; then
    if [ "$(id -u)" -eq 0 ] || command -v sudo >/dev/null; then
        SUDO=""; [ "$(id -u)" -eq 0 ] || SUDO="sudo"
        log "System libraries (headless GL for MuJoCo/robosuite)"
        $SUDO apt-get update -qq
        $SUDO apt-get install -y -qq --no-install-recommends \
            git build-essential patchelf \
            libgl1 libglew-dev libosmesa6-dev libegl1 \
            libglib2.0-0 libsm6 libxext6 libxrender1 >/dev/null
    else
        echo "No root and no sudo; skipping apt. Re-run with SKIP_DEPS=1 to" \
             "silence this, and make sure libegl1/libosmesa6-dev are present."
    fi
fi

# ------------------------------------------------------------------- python
log "Python package"
python -m pip install -q --upgrade pip
python -m pip install -q -e ".[dev]"

log "Third-party: LIBERO and VLA backbone"
mkdir -p "$DEPS_DIR"
clone_or_skip() {  # $1=url $2=dir
    if [ -d "$DEPS_DIR/$2" ]; then
        echo "    $2 present, skipping"
    else
        git clone --depth 1 "$1" "$DEPS_DIR/$2"
    fi
}
clone_or_skip https://github.com/Lifelong-Robot-Learning/LIBERO.git LIBERO
clone_or_skip https://github.com/openvla/openvla.git openvla
python -m pip install -q -e "$DEPS_DIR/LIBERO"
python -m pip install -q -e "$DEPS_DIR/openvla"

# ------------------------------------------------------------- environment
# MuJoCo defaults to GLFW, which needs a display. In a container there is none,
# and every rollout fails with a GL context error that looks like a policy bug.
ENVFILE="$ROOT/.env.sh"
cat > "$ENVFILE" <<'ENVEOF'
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-0}
export TOKENIZERS_PARALLELISM=false
ENVEOF
echo "    wrote $ENVFILE  (source it, or export these yourself)"
# shellcheck disable=SC1090
source "$ENVFILE"

# ------------------------------------------------------------------ verify
log "Verifying"
python - <<'PYEOF'
import os, sys, torch

print(f"    torch {torch.__version__}  cuda {torch.version.cuda}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    gb = p.total_memory / 1e9
    print(f"    gpu   {p.name}  {gb:.0f} GB")
    if gb < 45:
        print("    note: <48 GB -- fine for evaluation, likely OOM for "
              "7B fine-tuning", file=sys.stderr)
else:
    print("    no CUDA device visible", file=sys.stderr)
print(f"    MUJOCO_GL={os.environ.get('MUJOCO_GL')}")
PYEOF

log "Headless render check"
if python - <<'PYEOF'
import os
os.environ.setdefault("MUJOCO_GL", "egl")
from libero.libero import benchmark
bm = benchmark.get_benchmark_dict()["libero_spatial"]()
print(f"    libero_spatial: {bm.n_tasks} tasks")
PYEOF
then
    echo "    render check passed"
else
    echo "    RENDER CHECK FAILED -- resolve before running rollouts." >&2
    echo "    Usually a missing libegl1/libosmesa6-dev or MUJOCO_GL unset." >&2
    exit 1
fi

log "Smoke tests"
PYTHONPATH="$ROOT" python "$ROOT/tests/test_smoke.py"

cat <<'EOF'

Setup complete. Remember to `source .env.sh` in new shells, or export
MUJOCO_GL=egl yourself, before running any evaluation.
EOF
