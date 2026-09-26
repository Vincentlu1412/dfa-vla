# RunPod逐步执行手册

## 服务器与成本护栏

首选普通按需GPU Pod，不用Serverless：训练、MuJoCo闭环和反复排错需要长进程与SSH。首选Secure Cloud的RTX A6000 48GB，A40 48GB为同级备选；至少8 vCPU、64GB RAM、200GB持久卷。只有48GB实测OOM或A100单位吞吐更便宜时才升级A100 80GB。镜像固定为：

```text
runpod/pytorch:2.2.0-py3.10-cuda12.1.1-devel-ubuntu22.04
```

首次环境和100-step pilot设置4小时自动终止。创建前在实时GPU列表确认价格与库存；不要依据论文文档中的旧价格下单。数据、模型缓存、checkpoint和日志都放`/workspace`持久卷。自动终止会删除Pod，持久卷仍计费。

## 1. 安装与锁定环境

把`DFA-VLA-v11.2-engineering.zip`放到`/workspace`后，在Pod执行：

```bash
cd /workspace
unzip DFA-VLA-v11.2-engineering.zip
cd DFA-VLA
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y git git-lfs unzip python3-venv python3-dev libgl1 libegl1 libgles2 libglfw3 libosmesa6 tmux
git lfs install
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
export PIP_CACHE_DIR=/workspace/pip-cache
export HF_HOME=/workspace/hf-cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false
export TF_CPP_MIN_LOG_LEVEL=2
python -m pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -e '.[sim,openvla,test]'
python scripts/fetch_sources.py
python -m pip install --no-deps -e vendor/LIBERO
python -m pip install --no-deps -e vendor/openvla
python -m pip install --no-deps -e vendor/MobileSAM
python -m pip install --no-deps -e vendor/segment-anything
python -m pip install --no-deps -e vendor/dlimp_openvla
python -m pip check
python -m pytest -q
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -m pip freeze > environment.lock.txt
```

任何一步失败就停在该步并保留完整输出，不继续训练。

## 2. 下载分割权重与官方RLDS数据

```bash
cd /workspace/DFA-VLA
source .venv/bin/activate
mkdir -p checkpoints /workspace/datasets
wget -O checkpoints/mobile_sam.pt https://github.com/ChaoningZhang/MobileSAM/raw/f706ad9c4eb7f219c00d9050e46328518ffb65d2/weights/mobile_sam.pt
wget -O checkpoints/sam_vit_h_4b8939.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
git clone https://huggingface.co/datasets/openvla/modified_libero_rlds /workspace/datasets/modified_libero_rlds
sha256sum checkpoints/mobile_sam.pt checkpoints/sam_vit_h_4b8939.pth > checkpoints/segmentation.sha256
du -sh /workspace/datasets/modified_libero_rlds /workspace/hf-cache
```

该RLDS仓库约10GB并包含四套修改后的LIBERO数据。训练脚本使用其中的`libero_spatial_no_noops`、`libero_object_no_noops`、`libero_goal_no_noops`和`libero_10_no_noops`。

## 3. 官方OpenVLA闭环smoke test

```bash
python scripts/lock_openvla.py --suite spatial
OPENVLA_REVISION=$(cat checkpoints/openvla_spatial_revision.txt)
dfavla prepare --config configs/libero_spatial_smoke.json --libero vendor/LIBERO --out runs/spatial-clean
dfavla run --scenes runs/spatial-clean --libero vendor/LIBERO \
  --model openvla --checkpoint openvla/openvla-7b-finetuned-libero-spatial \
  --revision "$OPENVLA_REVISION" --device cuda:0 --out runs/openvla-spatial-smoke
```

一回合失败不等于工程错误；先检查动作是否有限、gripper方向、图像方向和日志是否完整。不能换seed只保留成功回合。

## 4. 三个匹配训练variant的100-step pilot

```bash
DATA_ROOT=/workspace/datasets/modified_libero_rlds
BASE=openvla/openvla-7b-finetuned-libero-spatial
REV=$(cat checkpoints/openvla_spatial_revision.txt)

python scripts/train_sparse_openvla.py \
  --variant dense --checkpoint "$BASE" --revision "$REV" \
  --data-root "$DATA_ROOT" --dataset-name libero_spatial_no_noops \
  --out runs/train-spatial-dense-pilot --max-steps 100 --seed 0

python scripts/train_sparse_openvla.py \
  --variant sparse_global --checkpoint "$BASE" --revision "$REV" \
  --data-root "$DATA_ROOT" --dataset-name libero_spatial_no_noops \
  --out runs/train-spatial-sparse-global-pilot --max-steps 100 --top-k 5 --rho 0.9 --seed 0

python scripts/train_sparse_openvla.py \
  --variant dfa --checkpoint "$BASE" --revision "$REV" \
  --data-root "$DATA_ROOT" --dataset-name libero_spatial_no_noops \
  --mobile-sam-checkpoint checkpoints/mobile_sam.pt \
  --proposal-cache /workspace/proposal-cache \
  --out runs/train-spatial-dfa-pilot --max-steps 100 --top-k 5 --rho 0.9 --seed 0
```

三个run都必须产生`completed.json`、`train.jsonl`和`final/manifest.json`。DFA首轮会填充proposal缓存，后续epoch会快很多。48GB显存不足时先把`--crop-encode-chunk-size 8`改为4或2；这不改变候选和结果，只改变视觉crop分批编码。

## 5. 训练checkpoint闭环验证

```bash
dfavla run --scenes runs/spatial-clean --libero vendor/LIBERO \
  --model dfa --factory dfavla.sparse_policy:load_sparse_policy \
  --checkpoint runs/train-spatial-dfa-pilot/final --device cuda:0 \
  --out runs/dfa-spatial-smoke
```

`load_sparse_policy`会验证manifest内每个文件的SHA-256；缺失LoRA、MobileSAM或稀疏权重会直接报错，不会用OpenVLA冒充DFA。

## 6. 0/3/5/8 clutter的两个协议

```bash
dfavla prepare --config configs/pilot.json --libero vendor/LIBERO --out runs/clutter-collidable-pilot
dfavla prepare --config configs/pilot_visual_only.json --libero vendor/LIBERO --out runs/clutter-visual-only-pilot
dfavla scene-sheet --scenes runs/clutter-collidable-pilot --out runs/clutter-collidable-preview.png
dfavla scene-sheet --scenes runs/clutter-visual-only-pilot --out runs/clutter-visual-only-preview.png
```

collidable是主现实扰动，visual-only使用相同3D几何但关闭接触，用于区分视觉下降与物理碰撞。两个协议要分表报告，不能混成一个成功率。

## 7. 分割与完整路径延迟

先从同一scene保存一张`same-frame.png`，在同一GPU、相同AMG网格下运行：

```bash
python scripts/benchmark_sam.py --backend mobile --checkpoint checkpoints/mobile_sam.pt \
  --image same-frame.png --points-per-side 16 --points-per-batch 64 --out runs/mobile-latency.json
python scripts/benchmark_sam.py --backend vit_h --checkpoint checkpoints/sam_vit_h_4b8939.pth \
  --image same-frame.png --points-per-side 16 --points-per-batch 64 --out runs/samh-latency.json
python scripts/benchmark_pipeline.py \
  --factory dfavla.sparse_policy:load_sparse_policy \
  --checkpoint runs/train-spatial-dfa-pilot/final \
  --frame same-frame.png --instruction "pick up the black bowl" \
  --device cuda:0 --out runs/dfa-pipeline-latency.json
```

SAM脚本分别报告`set_image`、缓存单提示decoder和完整自动掩码生成；论文完整pipeline数字只用第三条策略端到端测量，不能把前两项相加代替。

## 8. 主实验与sensitivity

pilot确认损失下降、显存稳定、策略动作有效后，再确定主训练步数。所有主实验使用seed 0/1/2独立训练。rho取0.5/0.7/0.8/0.9/0.95，每个rho独立权重；Goal的K取2/5/10/20/全部，既做同一权重推理改变K，也做各K独立重训。DFA训练的`--top-k all`保留全局与局部候选并屏蔽batch padding；它不同于只含256个全局token的dense控制。

以下命令按顺序生成独立权重，避免五个设置同时占满显存：

```bash
python scripts/run_sensitivity.py rho \
  --checkpoint "$BASE" --revision "$REV" --data-root "$DATA_ROOT" \
  --dataset-name libero_spatial_no_noops --out-root runs/rho-seed0 \
  --mobile-sam-checkpoint checkpoints/mobile_sam.pt \
  --proposal-cache /workspace/proposal-cache --max-steps 100 --seed 0

GOAL_BASE=openvla/openvla-7b-finetuned-libero-goal
python scripts/lock_openvla.py --suite goal
GOAL_REV=$(cat checkpoints/openvla_goal_revision.txt)
python scripts/run_sensitivity.py goal-k \
  --checkpoint "$GOAL_BASE" --revision "$GOAL_REV" --data-root "$DATA_ROOT" \
  --dataset-name libero_goal_no_noops --out-root runs/goal-k-seed0 \
  --mobile-sam-checkpoint checkpoints/mobile_sam.pt \
  --proposal-cache /workspace/proposal-cache --max-steps 100 --seed 0
```

同一Goal权重的推理时K曲线使用五个新的评测目录，并分别增加`--top-k-override 2`、`5`、`10`、`20`、`all`。每个run的`model_metadata.evaluation_override`会留下实际K，防止曲线混标。

正式评测每套10任务、每任务50个官方初态、3个评测seed。先跑clean四套suite，再跑Spatial的两种clutter。原始episode日志、视频、环境锁、checkpoint manifest和汇总表全部保留。

## 9. 成本控制

训练完成或等待决定时立即停止GPU。checkpoint、数据、cache确认在持久卷后再删除Pod；不再使用的持久卷也要删除，否则停止GPU后仍有存储费用。每次新建Pod都设置自动终止时间，正式长跑按预计时长加20%余量，不设置无限运行。
