#!/bin/bash
# 用法：bash runpod/eval_parallel.sh dfa   （对 runs/train-dfa-1000/final 评测 4 个分片）
V=${1:-dfa}
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HOME=/tmp/hf-cache MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TOKENIZERS_PARALLELISM=false TF_CPP_MIN_LOG_LEVEL=2 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python MPLBACKEND=Agg LIBERO_CONFIG_PATH=/tmp/libero_cfg DFA_PPB=4 TF_FORCE_GPU_ALLOW_GROWTH=true PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /tmp/DFA-VLA
for i in 0 1 2 3; do
  ( python scripts/eval_wrap.py 0.28 --scenes runs/scenes-s$i --libero vendor/LIBERO --model dfa \
      --factory dfavla.sparse_policy:load_sparse_policy --checkpoint runs/train-$V-1000/final --device cuda:0 \
      --out runs/eval-${V}1000-s$i > runs/logs/eval_${V}1000_s$i.log 2>&1; echo DONE_s$i=$? >> runs/logs/chains.log ) &
  sleep 25
done
wait; echo MAIN_DONE >> runs/logs/chains.log
