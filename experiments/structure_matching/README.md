# 官方起点的局部结构匹配实验

仅在 `fre3.frequency_refine` 的高频通道门控之后加入局部残差修正。
保留官方硬频带、两个原门控、融合投影、通道交叉注意力和主干。
不加入 TKSA、软频带、RGB 或专家。三个实验都独立加载 `ckpt/adair5d.ckpt`。

## 一条命令离线运行

```bash
bash scripts/run_structure_matching.sh
```

默认串行运行三组，每组40轮，每轮3072样本（1536个batch、384次更新）：

| 名称 | 局部修正 | 损失 |
| --- | --- | --- |
| conv | 固定5×5深度卷积，接受同样的低/高频条件 | L1 |
| match | 独立Q/K匹配表征，5×5空间邻域聚合，V来自调制前高频 | L1 |
| supervised | 与match完全相同的架构和初始化 | L1＋训练集干净结构关系KL |

匹配与监督组只有损失不同；卷积与匹配组参数近似相同，卷积组多144个参数。
计算量与显存不保证相同，尤其局部匹配使用unfold。不是CART专家，也不是TKSA通道注意力。
新增修正系数gamma初始化为0，初始输出与官方载体一致。
第一步重建梯度先更新gamma，后续进入修正算子；监督组还通过关系KL更新Q/K。

可选同预算官方继续训练对照（此前实验若预算/学习率等不一致，不能当作严格匹配对照）：

```bash
bash scripts/run_structure_matching.sh --arms control conv match supervised
```

默认不重复原结构训练，遵循已有对照可复用的偏好。
`--dry-run`仅打印命令，不生成日志、不训练。重复执行原命令从完整epoch的last.ckpt续训。
改变学习率、轮数或监督权重需要新`--tag`，不能把不同配方悄悄拼接。

## 共同训练设置

- batch=2，累积4，192裁块，原始任务采样比例，固定seed=20261013。
- BF16；解冻Decoder、Latent和频率模块，Encoder冻结。
- 恒定学习率：主干2e-6，原频率模块5e-6，新增参数5e-5；不随40轮预算衰减。
- 新增路径不是先冻结主干单独预训；上述参数从开始一起优化。
- 关系KL仅对训练batch中的去雨和三档去噪生效。系数前768次成功更新线性升到0.001。
- teacher是干净图在两种平滑尺度下的局部RGB对比描述子，非可训练网络。
  它只是结构关系代理，不能直接称为真实语义对应。描述子归一化有对比度下限；
  teacher和student都排除自身和边界外邻居，防止关系目标退化为自匹配。
- 推理只有退化图；不保存teacher、不提供干净图、不计算辅助损失。
- 每5轮报告，不自动停训或降学习率。非有限梯度会在更新前报错。
- 只保留last和一个best-balanced；选优是五类验证PSNR增益等权平均，去噪三档先平均。
  无去雨硬门槛、无负增益额外惩罚、无单退化最优权重。

## 验证与解释

初始化先跑固定验证集，记录`initial_validation.json`，确认新增分支没有初始恢复损伤。
每轮同时记录PSNR/SSIM，以及雨噪的平坦区、强边缘区、弱纹理代理区域MSE。
去雨还记录输入与GT近乎一致的结构区误差，以及输入与GT差异较大区域误差；
后者不是纯雨残留，不能把其中所有误差都解释为未去除雨丝。
这些区域来自GT，只用于验证诊断，不用于推理或选优。

图24、74只作测试集展示，不能加入训练或据此选择轮次。已有可视化和PNG诊断由
`python -m experiments.rain_background_audit`生成。训练中使用的是训练划分的干净图。

比较顺序：conv对已有基线检验局部容量；match对conv检验自适应聚合；
supervised对match检验结构监督。若只有整体PSNR改善但背景损伤不减，
不能声称解决了结构误伤；若KL下降但恢复不变，也不能宣称机制有效。
这一版是验证原型，不是已证明的可靠匹配或论文创新。

## 完成后测试

```bash
bash scripts/evaluate_structure_matching.sh
```

默认测试每组验证最优：LOL15、BSD68三档、Rain100L100、SOTS500、本地GoPro全量。
保存图片、逐图指标，支持断点续测。GoPro使用256分块、32重叠，其余整图推理。
阶段顺序：低光照、去噪、去雨、去雾、去模糊。
可以先用`--tasks derain denoise`检查雨噪，但同一结果目录的任务范围固定，
更换范围应直接调用evaluate入口使用新的`--result-name`。

报告：`experiment_results/structure_matching/structure-matching-v1/{arm}/`。
权重：`experiment_checkpoints/structure-matching-v1-{arm}-40-seed20261013/`。
这些文件与原软频带＋TKSA实验隔离，不修改原权重、源代码校验或恢复状态。
