#!/bin/bash
# 用法：先把代码放到 /tmp/DFA-VLA（即本仓库的 dfavla_clutter/），再运行本脚本。
set -x
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git git-lfs unzip libgl1 libegl1 libgles2 libglfw3 libosmesa6 libglvnd0 libglx0 libegl-mesa0
mkdir -p /usr/share/glvnd/egl_vendor.d
[ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] || echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
cd /tmp/DFA-VLA
export PIP_CACHE_DIR=/tmp/pip-cache HF_HOME=/tmp/hf-cache
pip install -q -e '.[sim,openvla]'
pip install -q "tensorflow-metadata==1.14.0"
python scripts/fetch_sources.py            # 克隆 LIBERO / openvla / MobileSAM / segment-anything / dlimp_openvla 到 vendor/
for d in LIBERO openvla MobileSAM segment-anything dlimp_openvla; do pip install -q --no-deps -e vendor/$d; done
mkdir -p checkpoints runs/logs /tmp/datasets /tmp/proposal-cache
echo SETUP_DONE
