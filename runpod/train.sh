#!/bin/bash
# 用法：bash runpod/train.sh dfa|dense|sparse_global
V=${1:-dfa}
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HOME=/tmp/hf-cache MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TOKENIZERS_PARALLELISM=false TF_CPP_MIN_LOG_LEVEL=2 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python MPLBACKEND=Agg TF_FORCE_GPU_ALLOW_GROWTH=true
cd /tmp/DFA-VLA
python scripts/lock_openvla.py --suite spatial
REV=$(cat checkpoints/openvla_spatial_revision.txt)
EXTRA=""
if [ "$V" = "dfa" ]; then EXTRA="--mobile-sam-checkpoint checkpoints/mobile_sam.pt --proposal-cache /tmp/proposal-cache"; fi
python scripts/train_sparse_openvla.py --variant "$V" \
  --checkpoint openvla/openvla-7b-finetuned-libero-spatial --revision "$REV" \
  --data-root /tmp/datasets/modified_libero_rlds --dataset-name libero_spatial_no_noops \
  $EXTRA --out runs/train-$V-1000 --max-steps 1000 --save-every 250 --top-k 5 --rho 0.9 --seed 0 \
  > runs/logs/train_${V}_1000.log 2>&1
echo EXIT=$? >> runs/logs/train_${V}_1000.log
