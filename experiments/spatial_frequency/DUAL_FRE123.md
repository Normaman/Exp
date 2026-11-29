# 三尺度双向空频融合：单组入口

```bash
# 检查实际命令，不训练、不写结果
bash scripts/run_dual_spatial_frequency.sh --dry-run

# 用户离线启动：只跑dual一组
bash scripts/run_dual_spatial_frequency.sh

# 训练后测试：验证集选出的最佳权重，保存图片，默认完整GoPro
bash scripts/evaluate_dual_spatial_frequency.sh
```

训练入口始终选择dual。默认tag为`dual-fre123-s25-v1`，与20处TKSA实验及旧四组队列隔离。
自定义`--tag`、`--epochs`时，测试命令传入相同参数。中断后重新执行同一训练命令恢复完整epoch。
当前其他实验不会被终止；GPU上有项目训练/评估时，入口拒绝启动。

## 结构

- 从已测试最优`soft-tksa-extension-v1-b2-soft-40-seed20261013/best-balanced.ckpt`初始化。
- 保留三尺度软频带、原FreRefine、原频带提取交叉注意力，以及单处`decoder_level1.2.attn` TKSA。
- fre1(1/8)、fre2(1/4)、fre3(1/2)各自建立独立参数的空间分支和双向交换。
- 每尺度先计算`S0=S+Conv(S)`、`F0=FreRefine(L,H)`。
- 并行计算`S1=S0+Attn(Q(S0),K(F0),V(F0))`和`F1=F0+Attn(Q(F0),K(S0),V(S0))`。
- 拼接S1/F1、投影，接回原para1/para2残差接口；共6个新增空间交叉注意力。
- 替换每个Fre末端的channel_cross_agg；旧聚合仅作冻结迁移与诊断参考，完全迁移后不执行。
- 未叠加20处TKSA、额外编码器、RGB分支或专家。

## 共同训练设置

40轮；每轮3072抽样、1536微批次、384次优化更新；patch192、batch2、累积4、BF16。
去噪仅sigma25，与去雨、去雾、去模糊、低光照各20%采样。
Decoder/Refinement、Latent及频率模块解冻，早期Encoder冻结。
恒定LR：主干2e-6、原频率参数5e-6、新融合/软频带头/TKSA混合参数5e-5；最终图像L1损失。
前1536次成功更新(4轮)从旧聚合过渡到新融合；不代表迁移完成时必然无损。
每轮370个固定验证条件；每5轮打印趋势，并诊断关闭/打乱交换及屏蔽分支的影响。
只保留完全迁移后的五任务平均指标最佳权重及last，不自动停训或降学习率。

预检包含每任务一个真实验证裁块的迁移前/纯替换指标，以及4次临时合成优化更新。
GPU预检由用户运行入口时执行，不保存其更新后的权重，也不构成正式训练或性能结论。

结果：`experiment_results/spatial_frequency/dual-fre123-s25-v1/dual/`。
权重：`experiment_checkpoints/dual-fre123-s25-v1-dual-40-seed20261013/`。
模型实现及旧实验指纹保持不变，详见同目录README.md。
