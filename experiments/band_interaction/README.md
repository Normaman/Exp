# 带内／带间注意力：保留已训练空频融合，替换FreRefine

默认起点是已完整测试的三尺度双向空频融合第13轮last：
`experiment_checkpoints/dual-fre123-s25-v1-dual-40-seed20261013/last.ckpt`。
保留其软频带、单处TKSA和六个外部空间交叉注意力；本实验不改旧Python文件或旧检查点。
源文件的哈希写入配置；不要覆盖来源last。若另选来源，用新的tag并传入完整dual检查点。
数据抽样从来源的下一轮继续：默认原载体40轮＋dual13轮，因此抽样epoch从53开始。

## 一条命令离线排队

```bash
# 只检查配置与命令，不训练、不写正式结果
bash scripts/run_band_interaction.sh --dry-run

# 依次运行三组，各40轮（默认包含所有必要对照）
bash scripts/run_band_interaction.sh

# 若只运行主实验
bash scripts/run_band_interaction.sh --arms inter

# 由用户运行短GPU预检；不保存临时优化结果
bash scripts/run_band_interaction.sh --arms inter --preflight-only

# 完成后按验证最佳权重测试，保存PNG，默认完整611张GoPro
bash scripts/evaluate_band_interaction.sh

# 当前inter组：依次测试验证最优与last，均保存图片、完整GoPro
bash scripts/evaluate_band_interaction_best_last.sh

# 也可分别运行
bash scripts/evaluate_band_interaction_best_last.sh --which best
bash scripts/evaluate_band_interaction_best_last.sh --which last
```

最优与last输出分别为`evaluations/cart_ablation_band_interaction_inter/inter-best-full-test/`
及`inter-last-full-test/`，其中包含`summary_metrics.csv`、`per_image_metrics.csv`和`restored_images/`。
last指最新完整epoch；脚本启动时打印实际轮次。新入口位于包外，保留旧训练／评估源码指纹。

已有训练／评估占用GPU时拒绝启动，不会停止其他任务。中断后同一命令恢复原生优化器及完整epoch进度。
只训练过部分组时，测试也应传相同`--arms`。自定义tag/epochs在测试时传相同参数。

## 改动位置

每个`fre1/fre2/fre3`中的`legacy.frequency_refine`被独立替换：

```text
低频L ─┐
       ├─ 带内窗口注意力 ─ 带内/带间移位窗口注意力 ─ 低高频平均 ─ 原投影 ─ F
高频H ─┘

F继续送入已训练的双向空频融合；原外部融合保持完全启用，不重新迁移。
```

| 组 | 结构 | 要回答的问题 |
| --- | --- | --- |
| control | 第13轮dual原结构，同预算继续训练 | 继续训练本身能带来多少变化？不是重跑官方AdaIR |
| intra | 两层仅允许同频带空间匹配 | 局部空间聚合容量是否足够？ |
| inter | 第一层带内、第二层仅允许另一频带作为K/V | 允许跨频带参考是否带来额外恢复收益？ |

intra/inter共享投影形式、空间窗口、初始化、参数量及计算形状，仅第二层频带关系不同。
参数在L/H间共享，但三个尺度各有独立参数。窗口8×8，第二层移位4；使用相对空间位置偏置，
屏蔽padding和循环移位边界，不生成全图N×N矩阵。Q/K/V投影维度约为原通道的1/4。
参考LDT的带内／带间掩码组织；这是恢复特征上的改造，不是完整LDT复现。
没有Dformer、DA-SA的注意力矩阵FFT、DC-only划分、MoCo、退化分类或可靠度监督。
不能将其直接称为已提取到干净结构或可靠参考。

## 初始化与训练

新增注意力残差输出零初始化，末端投影继承旧FreRefine；新低高频输入按1/2缩放相加。
前3072次成功更新（8轮）在冻结旧FreRefine与新算子之间渐进切换；第0步与来源完全一致。
完全迁移后，旧SpatialGate/ChannelGate均不执行，不永久保留其并行贡献。
**新算子纯替换的初始输出并不等于旧FreRefine。8轮只是待验证的迁移预算，不保证无损或收敛。**
入口先用每任务一个固定验证裁块比较phase0/裸phase1，并做4次临时合成更新检查梯度和显存。
正式训练重新加载原始来源权重；预检结果不是最终性能预测。

各组40轮，五任务各20%，去噪仅sigma25；3072抽样／1536微批／384更新每轮，
batch2、累积4、patch192、BF16。Decoder、Refinement、Latent和频率模块解冻，早期Encoder冻结。
恒定LR：主干2e-6，原频率参数及继承投影5e-6，软频带／TKSA系数／已有外融合／新增注意力5e-5。
只使用最终图像L1；所有组新建AdamW，同样本流和预算。当前配置不做模块功能拟合或蒸馏。

370个固定验证条件；每轮输出PSNR/SSIM，每5轮报告窗口，不自动停训或降LR。
仅从完全迁移的轮次选一个五任务等权平均balanced-best，并保存last；测试集不参与选择。
完全迁移后每5轮在每任务2个固定验证样本上记录：旧FreRefine替回、移除第二注意力、
打乱K/V参考、均匀注意力，以及分别关闭fre1/fre2/fre3的第二注意力。
手工诊断还支持`fre2:no_low_to_high`等单方向模式；这些干预不能替代独立训练消融。

结果：`experiment_results/band_interaction/band-interaction-dual-v1/{control,intra,inter}/`。
权重：`experiment_checkpoints/band-interaction-dual-v1-{arm}-40-seed20261013/`。

优先判断inter相对intra是否改善去雨／去噪，并检查纹理损伤与残留；同时报告去雾、低光照、
去模糊代价。若两组相当，只支持增加局部处理的作用，不能声称跨频带机制有效。
若更可靠的匹配仍是瓶颈，本版本并未解决它，需要由关系干预进一步验证。
