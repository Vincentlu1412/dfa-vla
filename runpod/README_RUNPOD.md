# RunPod 复现手册（2026-09-26 实测版）

目标：在一台新的 A100 上重跑 DFA-VLA / dense / sparse_global 的 LIBERO-Spatial 训练与配对干扰评测。

## 0. 开机前
- 镜像：`runpod/pytorch:2.2.0-py3.10-cuda12.1.1-devel-ubuntu22.04`，1×A100 80GB（48GB 也能跑，但评测要少开进程）。
- 容器盘 ≥ 100GB（模型 15GB + 依赖 + 数据 + 输出）。**没有挂载卷时，停机/重启会清空容器盘：输出必须随时下载到本地。**
- 费用：A100 约 $1.6/小时；DFA 训练 ≈ 11 s/step（1000 步 ≈ 3 小时），dense ≈ 4 s/step。

## 1. 环境
```bash
# 把 dfavla_clutter/ 上传到 /tmp/DFA-VLA（或 git clone 后 cp -r dfavla_clutter /tmp/DFA-VLA）
bash runpod/setup_env.sh
```
再把 LIBERO RLDS 数据（`libero_spatial_no_noops`，约 1.8GB，来自 HF `openvla/modified_libero_rlds`）放到
`/tmp/datasets/modified_libero_rlds/`，MobileSAM 权重放到 `/tmp/DFA-VLA/checkpoints/mobile_sam.pt`。

## 2. 训练
```bash
bash runpod/train.sh dfa            # 或 dense / sparse_global；输出 runs/train-<variant>-1000
```

## 3. 评测（32 个配对场景 = tasks 0-3 × 2 episodes × 4 干扰等级）
```bash
bash runpod/prepare_scenes.sh       # 生成 runs/scenes-s0..3
bash runpod/eval_parallel.sh dfa    # 4 个分片并行；每个进程 ≈ 16GB 显存
python runpod/summarize_episodes.py dfa1000 "runs/eval-dfa1000-s*/task*/episode.json" runs/summary_dfa1000.json
```

## 4. 已踩过的坑（务必照做）
1. **TensorFlow 会占满整块 GPU 显存**（官方 OpenVLA 预处理用到 TF）→ 必须 `TF_FORCE_GPU_ALLOW_GROWTH=true`，否则多个评测进程全部 OOM。
2. `OMP_NUM_THREADS=8`（128 核宿主机上不设会极慢）。
3. MobileSAM 自动掩码生成的批大小用环境变量 `DFA_PPB=4`（只改批大小，不改结果），并用 `scripts/eval_wrap.py` 给每个进程限制显存。
4. `pip install` 后要固定 `tensorflow-metadata==1.14.0`（protobuf 3.20.3），否则 `runtime_version` 导入错误。
5. 需要 EGL：`apt-get install libegl1 libgles2 libglfw3 libosmesa6 libglvnd0 libglx0` 并写 `/usr/share/glvnd/egl_vendor.d/10_nvidia.json`。
6. `LIBERO_CONFIG_PATH=/tmp/libero_cfg`，`MUJOCO_GL=egl`，`PYOPENGL_PLATFORM=egl`，`PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python`。
7. 不要用 `pkill -f`（会杀掉自己的 shell）；启动长任务用 `Popen(..., start_new_session=True)`。
8. 中间检查点没有 MobileSAM 权重，只评测 `final/`。
9. 页面工具会拦截"看起来像 token/查询串"的输出，输出里把 `=?&%` 替换掉。

## 5. 本次真实结果（详见 `results/a100_20260925/`）
OpenVLA 22/32；LoRA dense 26/32；sparse_global 3/32；DFA-VLA(1000 步) 1/32。
