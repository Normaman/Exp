# Value 来源对照实验

统一离线训练，默认按 pre → conv → post 顺序运行，每组独立从 `ckpt/adair5d.ckpt` 初始化：

```bash
bash scripts/run_value_source.sh
```

每组上限40轮，1536个batch/轮，batch2、累积4、crop192、BF16、seed20261013、
original_profile采样及原验证划分。解冻 Decoder＋Latent＋原频率模块，编码器冻结。
主干2e-6、频率模块5e-6、新参数5e-5，恒定学习率；每5轮比较两个完整5轮窗口并汇报，
报告不改变学习率或提前停训。每组仅保留一个验证最优和last，重复同一命令恢复完整轮次，
保留Adam、调度器、局部接入进度及数据epoch。未保存的轮内进度需要重跑。

如果进程在验证最优保存后、滚动last保存前中断，best可能比last更新。
此时使用独立续训入口，按实际更新计数选较新的完整快照，并完整恢复原生Lightning状态：

```bash
bash scripts/resume_value_source.sh
```

该入口不会改写已有权重或训练源码，不重置Adam、不手工调整循环计数。
默认继续pre后再运行conv、post；仅继续pre可加 `--arms pre`。
通过 `bash scripts/resume_value_source.sh --dry-run` 可只检查来源、配置和命令，不启动训练。

## 本次改变和对照

只改 `decoder_level1[2].attn`。原频率划分、FreRefine、GDFN、其它注意力不变。
没有专家、软频带、RGB恢复分支、贡献KL或额外反向求导；已有RGB匹配条件沿用旧参考机制。
三个实验都只使用最终恢复L1，推理不输入GT或退化标签。

记原通道注意力输出为C，注意力前的qkv值为V。三个实验使用相同的恒定强度上限beta=0.25，
在前384次真实optimizer更新中从0线性接入，不改变学习率。

| 实验 | 局部修正 | 目的 |
| --- | --- | --- |
| pre | `P(A(V_aligned) - V_aligned)` | 检查从通道注意力之前取V是否更有效 |
| conv | `P(ConvLocal(V_aligned))` | 相近参数量的普通局部处理，检验动态参考是否必要 |
| post | `P(A(C) - C)` | 同损失、同设置的后置V对照，排除旧贡献KL的影响 |

最终输出统一为 `project_out(C + beta * correction)`。
`V_aligned = V * stop_gradient(RMS(C)/max(RMS(V),1e-6))`，RMS按每张图计算。
这项数值单位对齐避免将前置V更大的幅度误认为信息来源优势；并不保证三组修正幅度完全相等。
post也执行相同单位对齐，在正常非零范数下比例为1。

pre/post的匹配器完全相同，Q/K来源、RGB条件与原C兼容性统计相同；唯一处理差别为V来源。
共同使用可学习1×1投影P，初始化为单位映射，避免混淆不同特征坐标；P不是可学习残差gamma。
pre/post各新增11411参数，conv新增11427参数，相差16。卷积使用最近宽度的普通瓶颈，
所有参数均参与恢复，没有用于凑数的闲置参数。参数量接近不代表计算量相同。
新post相比旧贡献组，还改变了损失并增加共同投影P，因此旧结果仅作性能参考。

初始beta为0，三组加载官方权重后的输出均等价于官方实现；beta接入后不保证精度不下降。
前置V仍受退化影响，不能命名为干净结构，也不能预先断言该机制具有性能优势或论文新颖性。

## 运行检查

首次训练前自动做短GPU预检：每组4个合成batch的前向、L1反向和一次可丢弃的Adam更新，
检查有限梯度、参数分组和显存；只保存检查JSON，不保存训练权重。参数或源码变化后重新检查。
预检中的一次性耗时含启动开销，不能据此估算整轮速度。

```bash
bash scripts/run_value_source.sh --dry-run
bash scripts/run_value_source.sh --preflight-only
```

已有实验文件和旧权重不修改。当前实验配置、源码、数据和官方权重均有校验；
调整学习率、轮次或结构时使用新tag，避免覆盖或混用旧实验。

## 观察机制是否工作

训练日志记录局部修正相对范数、修正RMS、V幅度比例，pre/post另记录自参考概率。
验证记录平坦、边缘、弱纹理误差，以及去雨中近乎无雨的结构区与明显受雨影响区误差。
这些是GT定义的诊断代理，不是语义真值，不进入损失或选优规则。

每5轮在每个雨噪条件固定hash随机选8个验证样本，比较bypass/uniform/shuffle，
conv只比较bypass。`delta_psnr = intervention - native`，正值表示干预反而更好。
记录位于各组 `reference-interventions-XXX.json`，不影响学习率、选优或训练长度。
验证最佳依旧按五任务平均PSNR增益选择，三档去噪先平均，无门槛和回退惩罚。

判断顺序：先看pre能否超过post，再看能否超过相近容量conv，同时检查去雾和低光照回退；
如果关闭或打乱参考关系没有稳定损失，仍不能认定参考选择有效。
图24、74仅供测试后的可视化诊断，不用于训练、验证选优或设计阈值。

## 测试与汇总

训练后统一测试各组验证最优，保存PNG，每张图和每项退化完成后更新指标；
默认LOL、BSD68、Rain100L、SOTS和GoPro均完整评测，FP32，仅GoPro使用256/32重叠分块。

```bash
bash scripts/evaluate_value_source.sh
```

只测重点任务或采用固定随机100张GoPro：

```bash
bash scripts/evaluate_value_source.sh --arms pre --tasks enhance denoise derain
bash scripts/evaluate_value_source.sh --gopro-samples 100
```

不同任务范围和GoPro范围使用独立结果目录。若希望一次完成三组训练和测试：

```bash
bash scripts/run_value_source.sh --phase all
```

仅汇总已有记录：

```bash
bash scripts/run_value_source.sh --phase report
```

报告位于 `experiment_results/value_source/value-source-v1/`，权重位于
`experiment_checkpoints/value-source-v1-{pre,conv,post}-40-seed20261013/`。
汇总为 `validation_comparison.csv` 和 `test_comparison.csv`；正式测试集指标不能反过来用于选最优轮次。
