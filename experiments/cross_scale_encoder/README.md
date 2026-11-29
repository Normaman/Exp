# 原生网格跨尺度注意力

本版单独保存，上一版`experiments/multiscale_encoder`及其脚本、权重均未修改。
目标是比较“将粗尺度上采样后混合”和“细尺度直接选择粗尺度上下文”，不预先声称涨点。

## 具体修改

沿用独立上下文编码器H/2、H/4、H/8，以及原编码H/2、H/4两处融合。
新cross路径不调用插值：

1. Q来自细尺度原编码特征与同尺度上下文的拼接投影。
2. K、上下文V来自相邻粗尺度的原生网格。
3. 每个细尺度位置映射到自己的粗尺度父格，关注该父格周围有效的3×3粗尺度邻域。
   同一父格对应2×2个细尺度Q，它们分别计算注意力；没有全图HW×HW矩阵。
4. Q/K归一化后做空间相关性，加入可学习温度及相对位置偏置，FP32 softmax。
   边缘越界位置被屏蔽，不把补零当作上下文。初始位置偏置偏向邻近粗格，可被学习修改。
5. 得到细尺度位置的上下文描述，与同尺度上下文投影相加，预测细尺度局部聚合权重。
6. 最终恢复V仍从细尺度原特征提取，执行`detail + P(aggregate(V)-V)`。

注意区分两种V：跨尺度注意力的V携带粗尺度上下文，只参与恢复条件；
最终局部聚合的V携带细尺度待恢复内容。粗尺度不直接替代细节恢复输出。
这是不同空间分辨率的局部空间注意力，与AdaIR原有的通道注意力不同。
只支持相邻2倍尺度；模型输入与AdaIR一样需为8的倍数，评估器负责padding。

局限：父格与3×3搜索邻域仍按固定坐标对应，不是可变形采样或全局匹配。
更大的粗尺度感受野不保证能区分真实纹理与雨丝；粗尺度编码也可能丢失信息或出现混叠。
没有干净结构教师、可靠度监督或新增损失，不能称为已验证的可信匹配机制。

## 对照与训练

默认顺序cross、resize、conv，从相同官方权重独立训练：

| arm | 方法 | 新增活跃参数 |
| --- | --- | ---: |
| cross | 原生粗网格注意力选择上下文，再指导细尺度聚合 | 268208 |
| resize | 上一版双分支的插值对齐＋条件聚合 | 251784 |
| conv | 插值对齐＋普通卷积融合，宽度匹配cross总容量 | 268369 |
| original（可选） | 原AdaIR，同范围解冻继续训练 | 0 |

cross比resize多16424参数，因此两者的差值不能完全归因于取消插值或学习匹配。
conv与cross相差161参数，但算量、激活显存和训练速度仍可能不同。
若后续获得稳定收益，再补独立训练的固定空间权重、单尺度等严格消融。
原版全量解冻、同数据预算对照可沿用上一版original；冻结编码器的旧结果不能代替。

保持上一版预算：每组40轮、3072采样/轮、1536微批/轮、384次更新/轮，
batch2/累积4、patch192、BF16、seed20261013、original_profile、相同验证划分。
原Encoder/Latent/Decoder小学习率解冻，主干2e-6、频率5e-6、新模块5e-5，全程恒定。
仅最终L1；无专家、TKSA、Star或RGB恢复输出分支，原硬频率掩码、频率交互与GDFN不变。
这里并没有修正原小尺寸空低频引导行为，以避免把另一项变化混入融合比较。

所有arm统一在原TransformerBlock上使用非重入激活检查点，仅训练时重计算，
不改变模块参数、前向结构、损失或有效batch。它减少激活显存，但增加反向计算。
GPU预检同时驻留固定官方参考网络，避免仅检查训练模型而遗漏正式验证后的显存占用。
上一版original如使用不同内存执行策略，可作为数学结构与预算对照；严格复现仍可在本入口重跑original。

输出投影零初始化，使加载官方权重后初始输出一致。第一步主要更新融合输出投影，
第二步起上下文、Q/K、粗尺度V及细尺度聚合参数开始收到恢复梯度。
这种初始化只减少初始干扰，不保证训练后保留原有优势。

## 机制诊断

每5轮固定抽取每个雨噪验证条件8例，逐个融合尺度干预，另一尺度保持正常：

- bypass：关闭该处融合。
- shuffle：cross在粗尺度网格上平移上下文；resize/conv沿用上一版的最终条件平移。
- same_scale：cross移除整个粗尺度注意力项；resize/conv将粗尺度输入置零。
- uniform：仅cross，将跨尺度注意力改为有效邻域的均匀权重，保留上下文V与后续恢复。

`delta_psnr=intervention-native`，正值表示干预更好；保存输出变化RMS、区域误差、注意力熵与梯度。
这些是分布外干预，不能替代独立训练的消融，且不同arm的干预定义不完全相同。
关注是否超过普通卷积、关闭/均匀/打乱后是否有稳定损失，以及背景结构与退化残留是否同时改善。
选择权重仍只按五任务平均PSNR增益，三档去噪先平均，没有单任务门槛或回退惩罚。
每5轮打印窗口趋势；不自动停训、不自动降学习率。

## 命令

```bash
# 一次排队cross、resize、conv，离线启动
bash scripts/run_cross_scale_encoder.sh

# 只运行新cross（其它组已有严格对齐结果时）
bash scripts/run_cross_scale_encoder.sh --arms cross

# 仅显示命令，不执行训练、测试或写入
bash scripts/run_cross_scale_encoder.sh --dry-run

# 短合成GPU显存/反向/两次可丢弃更新检查，不保存训练权重
bash scripts/run_cross_scale_encoder.sh --preflight-only

# 完整测试并保存PNG，包含完整GoPro
bash scripts/evaluate_cross_scale_encoder.sh

# 或串行训练与测试
bash scripts/run_cross_scale_encoder.sh --phase all
```

可选`--arms original cross resize conv`，需要补原版同范围对照时使用。
如只需GoPro固定随机100张，加入`--gopro-samples 100`；默认完整测试。
重复命令恢复最近的完整last/best，保留优化器、调度器及原生循环，不手工改计数。
不同结构不能直接承接上一版检查点；本版默认重新加载官方权重公平比较。
初次自动GPU预检；遇到其它项目训练/测试会拒绝重叠，不停止其它任务。

结果：`experiment_results/cross_scale_encoder/cross-scale-encoder-v1/`。
权重：`experiment_checkpoints/cross-scale-encoder-v1-{arm}-40-seed20261013/`。
每轮固定570验证条件，每5轮`fusion-audit-*.json`；汇总表为`validation_comparison.csv`和`test_comparison.csv`。
测试图24/74只作事后诊断，不参与训练、验证选优或调参。

## 分别测试验证最优与最后一轮

独立入口位于训练包外，不改变已有训练源码指纹：

```bash
bash scripts/evaluate_cross_scale_snapshots.sh --which best
bash scripts/evaluate_cross_scale_snapshots.sh --which last
# 或按最优、最后轮的顺序一次测试两份
bash scripts/evaluate_cross_scale_snapshots.sh
# 分开测完后汇总两份已有结果，不调用GPU
bash scripts/evaluate_cross_scale_snapshots.sh --report-only
```

默认仅针对cross组、40轮配置，全部五任务及完整GoPro，保存PNG，FP32与原评估分块策略一致。
通过`--arm resize`或`--arm conv`选择其它组；支持`--tasks enhance denoise derain`缩小任务范围。
轮次读取检查点头信息，文件名epoch017表示已完成第18轮，不硬编码最优轮。
`last`默认必须已完成第40轮；显式`--allow-incomplete-last`才允许临时测试当前完整轮，并标为latest。
GPU空闲后运行；不会停止训练队列，也不会在训练期间抢占GPU。

结果位于`experiment_results/cross_scale_encoder/cross-scale-encoder-v1/snapshot_evaluations/`，
图片和指标按`cross-best-epoch018-full`、`cross-last-epoch040-full`等实际轮次分别保存。
顺序测试两份或使用report-only后，生成`cross-best-last-full-comparison.csv`，含PSNR/SSIM及last减best差值。
中断后重跑相同命令验证并续接已保存的逐图结果；不会训练或改写原权重。
