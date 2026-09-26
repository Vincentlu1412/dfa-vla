# DFA-VLA v11：可训练且可公平比较的方法定义

## 为什么替换v10实现

v10把独立DINOv2特征随机投影到LLaMA维度，再立刻用硬Top-K选择。随机投影在训练开始时没有稳定的图文语义，硬选择又切断了未入选token的梯度，因此容易从第一步就选错。v10还新增连续动作头，导致它与OpenVLA使用不同动作解码器，难以把结果差异归因于稀疏视觉机制。

v11改为从对应LIBERO套件的公开OpenVLA checkpoint出发，复用其融合DINOv2+SigLIP视觉编码器、已训练视觉投影、LLaMA因果解码器、动作token词表及反归一化统计。DFA只改变视觉候选和进入语言模型的视觉前缀。

## 前向路径

1. 对完整224×224图像运行OpenVLA的融合视觉主干与投影器，得到256个4096维全局视觉token。
2. 同步运行MobileSAM自动掩码生成，按predicted IoU、stability和坐标确定性排序，最多保留16个proposal。
3. 每个proposal把掩码外像素填为RGB(127,127,127)，裁出包围盒，再通过同一OpenVLA图像处理、视觉主干和投影器。对投影后的patch取均值，得到一个局部token。
4. 给局部token加零初始化的xyxy线性位置编码。全局token已经含视觉主干的位置结构，不重复添加。
5. 用不含BOS和动作标签的指令输入embedding均值作为文本查询，以有符号cosine给全部候选打分。Top-K选完后恢复原图patch/候选顺序，避免相近分数改变语言模型位置顺序。
6. 学习门控初始均值为rho；主设置rho=0.9以接近预训练OpenVLA的token幅值。视觉前缀按OpenVLA原格式插入BOS之后，即`[BOS; K visual; remaining text]`。
7. 继续用OpenVLA原动作token交叉熵训练与解码。视觉主干和投影器冻结；LLaMA仅在q_proj、v_proj上使用rank-8 LoRA。

## 主比较必须包含的四组

| 组别 | 视觉前缀 | 训练 |
|---|---|---|
| Published OpenVLA | 原256个全局token | 官方suite checkpoint原样 |
| LoRA-dense | 原256个全局token | 相同数据、步数、rank-8 q/v LoRA |
| LoRA-sparse-global | 只从256个全局token取Top-K | 相同训练预算 |
| DFA-VLA | 全局token与MobileSAM局部token共同Top-K | 相同训练预算 |

LoRA-dense控制额外训练预算，sparse-global控制“稀疏本身”，两者都不能省。否则审稿人无法判断提升来自继续训练、Top-K，还是局部候选。

## 损失与rho

主损失是OpenVLA原动作token交叉熵。门控正则是每个样本`|mean(alpha)-rho|`，乘以`lambda_gate=0.01`。v10的目标区域对齐损失被移除：公开LIBERO RLDS示范没有可靠逐帧目标mask，把SAM proposal本身当目标标签会形成循环论证。rho必须分别训练权重，不能只在推理时改数值。

## 参数量核对

LLaMA-2 7B有32层，q/v投影均为4096→4096。rank-8 LoRA参数为`32 × 2 × 8 × (4096+4096) = 4,194,304`。稀疏适配器包含xyxy位置投影16,384、两个门控向量8,192和一个门控偏置，共24,577。新增可训练参数预期为4,218,881；正式数字必须由实际checkpoint逐参数审计确认。

## clutter因果解释

主clutter仍使用固定可碰撞3D物体，反映更真实的视觉与接触联合干扰。新增`anchored_visual_only`控制组把同一几何体的contype和conaffinity设为0，只改变渲染而不产生接触。只有视觉无碰撞控制也下降，才能把部分差异归因于视觉杂乱。

## attention mass定义

使用教师强制动作序列中“预测第一个动作token”的查询位置，跨层、跨头平均。必须同时报告：对目标视觉token的绝对注意力质量，以及在全部视觉注意力条件下的目标占比。只报条件占比会让总视觉注意力很低的模型看起来虚高。目标mask由仿真器离线生成，只用于统计，不传入策略。

## 当前验证边界

本地CPU验证覆盖张量布局、无效proposal屏蔽、冻结权重梯度、动作token解码、attention位置、SAM缓存、可变候选collate和两种clutter接触设置。真实OpenVLA权重、真实RLDS训练、GPU延迟和LIBERO成功率仍需在RunPod执行；在这些运行完成前不得在论文结果表填写数字。
