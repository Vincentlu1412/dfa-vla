# 本次实际验证记录

日期：2026-09-22。

- 42项CPU逻辑测试全部通过；Python源码编译检查通过。
- v11测试覆盖OpenVLA前缀布局、冻结参数梯度、动作token解码、可变proposal padding、`K=all`掩码、目标mask软重叠、首动作attention位置、SAM内容缓存、RLDS collate和两种clutter接触协议。
- rho和Goal K独立训练入口完成dry-run；Goal K正确展开为2/5/10/20/all五个不可覆盖的run目录。
- 使用固定LIBERO源码，四个suite各1个初始场景完成真实MuJoCo恢复与RGB渲染；Spatial的0/3/5/8 clutter抽样场景也完成恢复和渲染。这些是场景验证，不是策略成功率。
- v11理论新增可训练参数为4,218,881：q/v LoRA 4,194,304，加位置与门控24,577。真实7B checkpoint加载后仍要保存逐参数审计结果。
- v11阅读PDF共7页，已逐页视觉检查。Word稿结构可打开、表格和图片关系完整；本机无法启动Word COM、WSL LibreOffice或本地LibreOffice，因此没有声称完成Word原生渲染验证。

以下仍需在RunPod完成：真实7B闭环smoke test、三个匹配variant训练、正式LIBERO成功率、两种clutter全量评测、MobileSAM/SAM-H/完整pipeline GPU延迟、真实attention mass、rho与K曲线。当前没有本项目成功率、训练完成checkpoint或GPU latency数字，也没有创建付费RunPod资源。

合成fixture和场景预览不得进入论文结果表。所有正式数字必须从不可覆盖run目录、manifest哈希和原始episode日志汇总。
