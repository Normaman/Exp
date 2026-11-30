# Fre3 低频条件局部聚合替换

入口：

```bash
bash scripts/run_fre3_local_aggregate.sh --dry-run
bash scripts/run_fre3_local_aggregate.sh
```

实验从 `ckpt/adair5d.ckpt` 独立初始化，仅替换 `fre3.frequency_refine` 中低频到高频的全局通道调制。高频到低频的 `SpatialGate`、`FreRefine.proj`、Fre3 外围交叉注意力，以及其他尺度均保留。

新模块用原 `ChannelGate(low)` 作为初始化先验，再由低/高频联合条件生成逐位置门控修正；同时用局部 Q/K 在 3×3 邻域内聚合高频 V。门控修正卷积零初始化、聚合残差系数初始为零，因此初始化时等价于官方 Fre3 恢复映射（仅有浮点舍入误差）。聚合输出投影保留随机初始化，避免“输出投影与残差系数同时置零”导致新路径首步梯度死锁。训练开始后新模块可以学习空间变化的操作和邻域信息传递。这里不是再加一条并列恢复分支：局部聚合被放进原 FreRefine 的高频恢复位置。

脚本串行比较三组，各自从同一官方权重开始：

| arm | Fre3 改动 | 用途 |
| --- | --- | --- |
| `control` | 原 FreRefine | 同训练预算续训对照 |
| `conv` | 保留原全局门控，添加局部卷积修正 | 控制新增局部容量的收益 |
| `aggregate` | 逐位置低频条件门控＋局部 Q/K/V 聚合，替代全局门控的唯一作用 | 检验目标交互机制 |

使用共同设置：40轮、每轮3072样本、192裁块、batch 2、梯度累积4、恒定学习率；只训练 decoder/latent/频率范围，Encoder 冻结。训练脚本不自动降学习率或提前停训。运行完整前可先用 `--dry-run` 查看实际命令；数据根目录、官方权重及其它设置可以通过同名参数覆盖。

该组只用于检验机制，不预先宣称有效。重点看雨噪整体指标及去雨近乎干净结构区误差、强边缘/弱纹理误差；如果 aggregate 只改善整体 PSNR、却没有缓解背景结构损伤，就不能把它解释成结构保护机制有效。

训练完成后评测三组完整验证/测试集：

```bash
bash scripts/run_fre3_local_aggregate.sh --phase evaluate
```
