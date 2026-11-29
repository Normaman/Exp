# StarIR DFFN 单模块迁移实验

来源：StarIR: Convolutional Image Restoration With Spatial-Frequency Fusion。
官方代码 https://github.com/c-yn/StarIR/blob/main/All_in_One/net/model.py 。
固定版本、原代码和MIT许可位于 `third_party/starir_reference/`。

本实验只借鉴官方DFFN，不实现完整StarModule/StarBlock，不复用旧Star专家，
也不把模块迁移视为已成立的创新或已经有效的去雨方法。

## 修改和适配理由

只将 `decoder_level1[2].ffn` 的原GDFN改为StarIR式DFFN，保持原注意力与三个频率模块。
官方DFFN的project_in、dwconv、project_out与AdaIR的GDFN兼容，直接复制全部已有权重。
在GDFN输出z之后学习每通道8×8窗口的实数频率响应W，空间聚合由原GDFN继续承担。
响应由所有输入共享，不是图像条件路由，也不能自动将高频解释为雨丝。

采用数学等价的增量写法：

`DFFN(z) = z + iFFT(FFT(z) * delta_W)`，即 `W = 1 + delta_W`。

delta_W初始化为0，第一轮前的模型输出严格保持原权重功能。
新增响应第一步就能收到重建梯度，不需要先拟合，也不使用可学习残差gamma。
对delta做AdamW衰减意味着偏向单位响应，与官方直接对W做衰减的优化参数化有所不同。

FFT采用FP32，频率修正再转回原输出dtype，以避免无意改变原BF16残差路径。
非8倍数形状在右/下反射或复制padding，再裁回原大小；这不保证学习后的窗口内部无接缝。

## 两组对照

| 组 | 修改 | 新参数，C96 |
| --- | --- | --- |
| dffn | 原GDFN后使用可学习8×8频率响应 | 3840 |
| spatial | 同位置使用普通7×7深度卷积的可学习增量 | 4704 |

两组都保留同样的GDFN权重、初始输出严格等价于官方。
目标FFN总参数分别81870与82734，相差约1.06%；这是相近容量对照，不是相同参数或FLOP。
已有同预算原AdaIR续训可以继续作为参考，不额外重复原版训练。
当前V组与新两组的插入位置和机制不同，其尚未完成的结果不能作为失败结论或同结构消融。

## 离线运行

```bash
bash scripts/run_star_ffn.sh
```

默认依次训练dffn、spatial两组，各自从官方AdaIR权重初始化，沿用当前小数据集方案：
40轮、每轮3072个样本、1536 batch、batch2/累积4、crop192、BF16、seed20261013。
解冻Decoder＋Latent＋原频率模块，编码器冻结。
主干2e-6、原频率模块5e-6、新滤波参数5e-5，全程恒定，最终L1损失，无专家、辅助KL或RGB恢复分支。
这不是4090完整数据集从零训练的150轮方案。

每轮在固定570个验证条件上与官方权重比较，并记录平坦/边缘/弱纹理与去雨背景结构误差。
按五任务平均PSNR增益选优，三档噪声先平均，无单任务门槛或回退惩罚。
每5轮报告五轮窗口趋势，不自动停止或降学习率。
每5轮对固定每档雨噪8个验证样本绕过新增滤波，检查实际恢复贡献；正delta表示绕过反而更好。
GT定义的区域只用于诊断，测试图24/74不用于训练或选优。

首次正式运行前自动做短GPU合成批次、反向及一次可丢弃的Adam更新，记录显存与有限梯度，
不保存训练权重。GPU被原训练占用时会拒绝同时启动，请在原任务结束或自行停止后运行。

```bash
bash scripts/run_star_ffn.sh --dry-run
bash scripts/run_star_ffn.sh --preflight-only
```

重复训练命令恢复最新完整快照（last或更晚的best），保留Adam、调度器、原生循环和采样epoch；
不会修改原实验文件或原权重。只保留last与一个验证最优，源码与数据受校验保护。

## 测试

```bash
bash scripts/evaluate_star_ffn.sh
```

选各组验证最优，保存PNG，默认完整LOL、BSD68、Rain100L、SOTS、GoPro；
仅GoPro使用256/32重叠分块，原生FP32测试。指标逐张保存并在每种退化结束后打印。

```bash
bash scripts/evaluate_star_ffn.sh --arms dffn --tasks enhance denoise derain
bash scripts/evaluate_star_ffn.sh --gopro-samples 100
bash scripts/run_star_ffn.sh --phase report
```

结果目录 `experiment_results/star_ffn/star-ffn-v1/`，权重目录
`experiment_checkpoints/star-ffn-v1-{dffn,spatial}-40-seed20261013/`。

重点判断：dffn是否超过spatial及同预算原版；去雨改善是否同时减轻背景结构损伤；
去雾/低光照是否回退；绕过滤波是否造成稳定损失；是否出现8像素窗口边界伪影。
在这些证据出现前，只能称为迁移原型，不能承诺更高指标或论文贡献。
