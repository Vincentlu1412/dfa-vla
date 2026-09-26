# DFA-VLA v11

这是根据论文审计结果重新实现的、以公开OpenVLA为预训练主干的实验工程。当前交付包含可训练稀疏前缀、MobileSAM候选与缓存、RLDS数据转换、完整梯度累积训练、checkpoint保存/校验、四套LIBERO评测、0/3/5/8 clutter、延迟与attention统计入口。项目不包含虚构的成功率；真实GPU状态记录在`validation/status.json`。

## v11的关键修改

v10的“随机DINO投影后硬Top-K”在训练开始时缺少可靠图文语义，而且新增连续动作头无法与OpenVLA公平比较。v11复用suite-specific OpenVLA的融合DINOv2+SigLIP视觉主干、视觉投影、LLaMA与动作token解码，只在BOS后插入从全局patch和MobileSAM局部crop中选出的K个视觉token。语言模型使用rank-8 q/v LoRA适配，视觉主干与投影器冻结。

必须报告四组匹配比较：官方OpenVLA、相同预算LoRA-dense、LoRA-sparse-global、DFA-VLA。这样才能分别控制继续训练、全局稀疏和SAM局部候选的作用。

## 完成状态

| 请求项目 | 已实现 | 仍需RunPod实测 |
|---|---|---|
| OpenVLA与DFA LIBERO基线 | 四套suite、官方适配器、v11 checkpoint策略、三种匹配训练variant | 真实权重闭环和主评测 |
| 0/3/5/8 clutter | 配对嵌套场景；可碰撞与视觉无碰撞两种协议 | 两策略三seed全量回合 |
| MobileSAM/SAM-H及整路径延迟 | 同帧同步测量与完整策略计时入口 | A6000/A40实测 |
| attention mass | 首动作查询位置、目标mask到全局patch/SAM候选的软重叠、绝对与视觉条件质量核算 | 仿真目标mask导出及真实attention |
| rho sensitivity | rho进入门控初始化/正则及独立训练配置 | 五个rho独立权重 |
| Goal K sensitivity | K=2/5/10/20/全部；固定权重评测覆盖与独立重训脚本 | RunPod执行两套曲线 |
| 参数与训练配置 | checkpoint manifest、源码/权重哈希、逐参数审计 | 真实7B加载后的最终审计文件 |

## 主要入口

```text
dfavla/models/openvla_sparse.py   OpenVLA兼容候选编码、Top-K、门控、动作token训练/解码
dfavla/proposals.py               MobileSAM/SAM-H、掩码crop、内容寻址缓存
dfavla/rlds.py                    OpenVLA RLDS转换和可变候选collator
dfavla/sparse_policy.py           自包含checkpoint的LIBERO策略
scripts/train_sparse_openvla.py   dense/sparse-global/DFA统一训练循环
scripts/run_sensitivity.py        rho与Goal K串行独立训练
dfavla/experiment.py              配对场景、闭环动作与逐回合证据
scripts/benchmark_sam.py          分割公共API延迟
scripts/benchmark_pipeline.py     完整policy路径延迟
```

模型定义见`docs/METHOD_V11.md`，RunPod可复制命令见`docs/RUNPOD_CN.md`。

本地验证：

```bash
python -m pytest -q
python scripts/check_core.py
```

当前本地测试覆盖42项逻辑检查。真实OpenVLA、MobileSAM与MuJoCo GPU运行必须按RunPod文档执行并保存原始日志；任何结果表数字都从不可覆盖的run目录汇总，不手填。
