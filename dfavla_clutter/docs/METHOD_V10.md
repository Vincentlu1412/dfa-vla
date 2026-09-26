# 方法与代码约束

## 与v9不同的明确决策

- 单帧、同步MobileSAM；SAM ViT-H为后续替换实验。
- DINOv2 ViT-L/14：224输入、256个patch、1024通道，去掉CLS/register。
- M最多16候选；每个crop重编码后平均patch得到1个局部token。
- 原始RGB范围[0,1]，先mask/crop，再按DINO输入约定normalize。传入MVSM的encoder_call负责规范化；不能先标准化全图再拿0去掩背景。
- 视觉投影1024→4096带bias；坐标xyxy→4096无bias，初始化零。
- 默认cosine而非abs；Top-K选完恢复候选原顺序；None表示全部保留。
- 两个无bias的4096→1门控向量；无门控消融设gate_mode='ones'，其门控权重不参与训练。
- 多模态顺序[F;完整文本]；最后有效文本隐藏状态→4096/256/7动作头。
- 语言主干与视觉主干冻结，无LoRA。不能给语言主干forward加no_grad，否则前缀训练梯度被切断。
- ρ目标是平均幅度。当前0.5只是起始提案，不是原论文历史ρ。
- 新辅助损失用场景内多正例，记录无匹配正例跳过比例；目标标签只用于训练。

## 真实预训练接入的验收

预训练LLaMA需接收inputs_embeds/attention_mask并返回last_hidden_state；不要直接把CausalLMOutput当隐藏状态。tokenizer需固定revision、模板、padding side和动作读出位置。实际左padding时还需正确position_ids，本原型的最后有效token定位测试不替代真实LLaMA padding验证。

加载后断言global shape=[B,256,1024]，local shape=[B,M,1024]，projected shape=[B,256+M,4096]，head output=[B,7]。运行一次真实动作损失backward，检查视觉投影和动作头梯度非零、冻结权重梯度为空。保存实际模型逐参数审计。

控制动作必须匹配LIBERO OSC_POSE归一化与gripper约定。训练数据转换和eval adapter共用一个转换函数。修改动作头后不能声称继承官方OpenVLA整套动作策略。

## 数据合同

每条训练样本至少有trajectory_id、task_id、frame_index、instruction、RGB、action和图像坐标约定。启用对齐损失还需训练相关对象标签及proposal匹配；须区分抓取物体与放置目的地。按照整条轨迹划分训练/验证，固定并哈希manifest；评测目标mask单独保存，不传入policy.predict。

## 无权重时的行为

DFA闭环入口必须同时拥有训练权重、加载factory、训练与预处理manifest和文件哈希。缺失即报错；没有随机策略、官方OpenVLA冒充DFA或编造成功率的fallback。

`train_step`是一批数据的一次optimizer update，尚未实现16步梯度累积或整套训练调度；配置里的effective_batch_size=16是计划值，不能写成已执行训练事实。

## 已知限制

attention计算函数可用但尚无真实模型hook；SAM计时脚本按公共API定义范围，不能把set_image计时标成纯kernel encoder时间；完整pipeline脚本需实际DFA适配器和有效checkpoint。当前clutter会改变物理碰撞，纯视觉归因需要另一个实验。
