# Star 编码器迁移修正：替换范围 × 拟合方式

这是独立的迁移对照，不修改`experiments/star_encoder/`、原拟合配方或原2048步状态。
**默认只拟合和检查，不会启动正式恢复训练。** GPU忙时拒绝启动，不停止其他任务。

## 四组回答两个问题

| arm | 实际替换 | 拟合输入与梯度路径 |
| --- | --- | --- |
| all_local | L1两块＋L2两块 | 各块单独接收教师输入 |
| all_joint | 同上四块 | 学生真实串联前向，后层误差可反传至前层替换块 |
| l2_local | 保留原L1，仅L2末端两块 | 单块教师输入 |
| l2_joint | 同上两块 | 学生真实串联前向 |

默认队列顺序：l2_joint、all_joint、l2_local、all_local。
l2组不是删除L1特征，而是恢复TKSA＋软频带来源权重中的原始L1全部参数。
L2位置为`encoder_level2.4`和`.5`；all组另包含`encoder_level1.2`和`.3`。
StarModule、DFFN、空间/频率算子与上一版相同，不叠加新恢复模块。

所有组从同一份原拟合`fit-last.pt`中的 **best_state** 取所需替换块，
其余权重从完整TKSA＋软频带第40轮来源恢复。当前best来自1920步，执行上限为2048步。
不会把2048步优化器的矩用于1920步权重；四组统一新建Adam。
新对照内部中断后恢复自己的权重、Adam、步数和抽样位置。

## 修正后的拟合

两种方法使用相同的逐样本相对特征MSE、相同教师目标和层数归一化：
每张样本分别按该教师块残差的均方幅度归一化，再在batch和目标块间平均。
这样不会由较亮样本共同决定较暗样本的归一化分母。
该归一化与v1的batch级分母不同，因此v2的all_local也需要跑：
不能直接拿v1历史末尾与v2联合组的差异，全部归因为串联拟合。

joint仅运行到学生真实Encoder L2末端，特征来自前面学生块的实际输出；
冻结的中间原块允许梯度经输入传播。使用激活检查点降低显存，
不运行Decoder反向，也不增加GT图像重建目标或教师输出图像损失。
教师只产生训练输入上的特征目标。只有选中的两块或四块被更新，其他参数和教师冻结。

每组额外固定2048次更新，batch2、patch192、AdamW 1e-4，默认FP32拟合。
可显式加`--prepare-precision bf16-mixed`，但这会改变配方，应使用新tag。
每128步检查每任务4张固定训练侧验证裁块，保存最优状态和完整拟合恢复状态。
不因早期通过或平台自动缩短预算，以保证这四组额外更新预算相同。
数据流从原2048步后继续，相同组看到相同输入；这不是从原2048步Adam状态原生续训。

各任务平均PSNR损失不超过0.15dB，才生成可用于正式训练的prepared权重。
比较队列会跑完其他组并汇总未通过者；初始化未通过时不进入正式训练。
该小样本门槛仍不保证整图无损或最终指标提升，不能作为论文性能结论。

## 离线命令

```bash
# 只看配置、权重来源和命令，不执行拟合、推理或训练
bash scripts/run_star_encoder_transfer.sh --dry-run

# 一条命令完成四组迁移对照；默认就是prepare，不会正式训练
bash scripts/run_star_encoder_transfer.sh

# 优先只检查“保留L1、仅L2、联合拟合”
bash scripts/run_star_encoder_transfer.sh --arms l2_joint

# 已通过初始化检查后，显式进行正式恢复训练；同命令可原生恢复
bash scripts/run_star_encoder_transfer.sh --arms l2_joint --phase train

# 只读CPU审计已有最佳拟合权重在该替换范围下的损伤，不更新参数
bash scripts/run_star_encoder_transfer.sh --arms l2_joint --phase audit --device cpu --prepare-per-task 1

# 训练后最优和最后都测，保存PNG，sigma25，完整611张GoPro
bash scripts/evaluate_star_encoder_transfer.sh --arms l2_joint
# 可选：--which best 或 --which last
```

`--phase prepare`有任一组未通过时，完成对照后返回退出码2，并明确打印“不进入正式训练”。
不是继续放宽门槛；各组的具体结果在`preparation/report.json`及总表中。
更改额外预算、学习率、精度等设置必须用新tag，例如`--tag star-transfer-v2-extra4096`。
如果没有旧的v1拟合状态，本实验会明确报错，不会偷偷从随机初始化重新开始。

正式训练保持每轮3072输入、batch2/累积4、patch192、五任务独立抽样、去噪sigma25。
所有活跃主干解冻，恒定分组学习率2e-6/5e-6/5e-5，默认40轮。
最终损失只有L1，不继续教师拟合；每5轮报告，不自动停训或降学习率。
沿用每轮370个固定裁块FP32验证；每5轮固定208张训练侧留出整图FP32验证负责选优，
使用与测试相同的PSNR/SSIM，只有GoPro采用256/32分块。

输出根目录：`experiment_results/star_encoder_transfer/star-transfer-v2/`。
四组准备结果总表：`preparation_comparison.json`。
每组拟合恢复状态：`{arm}/preparation/fit-last.pt`；通过后权重：`prepared.ckpt`。
正式权重：`experiment_checkpoints/star-transfer-v2-{arm}-40-seed20261013/`。
旧拟合状态只读，SHA与原配方均记录并校验。
