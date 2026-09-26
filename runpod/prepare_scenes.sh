#!/bin/bash
export OMP_NUM_THREADS=8 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TF_CPP_MIN_LOG_LEVEL=2 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python LIBERO_CONFIG_PATH=/tmp/libero_cfg
cd /tmp/DFA-VLA
for i in 0 1 2 3; do dfavla prepare --config configs/a100_shard$i.json --libero vendor/LIBERO --out runs/scenes-s$i < /dev/null; done
