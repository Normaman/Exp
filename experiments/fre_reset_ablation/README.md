# A/B/C 完整 Fre 重置对照

本实验不续训已停止的 lifting 组，不覆盖其权重，不进行教师拟合，也不自动启动训练。

| 组别 | 三个 Fre 的新初始化结构 |
| --- | --- |
| A | 当前 AFEM 起点中的原交互：软 FFT 分频、两个引导交叉注意力、FreRefine、末端交叉注意力 |
| B | 固定 Haar、四个独立子带恢复器、新初始化输出投影 |
| C | 与 B 相同的恢复器、输出投影，加可学习 prediction/update 及逆变换 |

**A 不是官方硬掩码 AdaIR**。保留当前起点的软分频定义，避免同时回退已验证的设置。
三个完整 `fre1/fre2/fre3` 的全部预训练参数（包括投影和缩放）均被丢弃。
其余权重从同一个 AFEM-best26 组合模型逐项复制，包括已有 Star 编码器、TKSA 和瓶颈 RFEM/AFEM。
B/C 均不使用软 FFT 条件，与此前的无条件 lifting 机制一致；A 与 B 的差异是整个恢复模块，不能解释为单独的小波效果。

## 初始化与公平性

- 不是把全部权重数值设零。卷积等依照构造器正常初始化。
- 三组使用原 Fre 标准缩放 `para1=0, para2=1`，初始三个 Fre 均为恒等映射，因此网络初始输出相同，但不等于原预训练模型输出。
- 初始修正分支内部梯度为零是这个缩放带来的预期现象；缩放获得梯度后内部可以学习。记录每轮首个反传的梯度与缩放大小，不将首步为零误判成机制死亡。
- B/C 每个对应的初始张量完全一致，C 的 P/U 输出头从零开始；B 中 P/U 不参与运算或优化。
- A 不同结构的张量无法逐项匹配；使用固定的逐尺度种子。记录各组参数量，A/B 并非参数或 FLOPs 匹配。
- 优化器全部新建。整个 Fre（包括缩放、A 的 cutoff）统一使用新模块学习率，避免组名误分配。
- 非目标权重 SHA256、B/C 重置权重 SHA256 均会校验。验证不使用教师输出作为训练目标。

## 默认训练

每组20轮，三组顺序运行，总计60组轮次。每轮3072次样本抽取，patch192，等效 batch8，每轮384次更新，每组7680次更新。
仅用压缩数据集，五类退化等概率抽样，去噪仅 sigma25。三个组的分组10%验证划分、样本顺序、增强和噪声种子相同。
主干全量联合训练：主干5e-6、保留改进1e-5、重置 Fre 5e-5。学习率恒定，L1，无拟合、无自动早停/降学习率。

RTX4090（不通过 nohup 或管道启动，直接显示进度且写 console.log）：

```bash
cd /root/Exp
bash scripts/run_fre_reset_abc_server.sh --dry-run
bash scripts/run_fre_reset_abc_server.sh --preflight-only
bash scripts/run_fre_reset_abc_server.sh
```

CPU preflight 只检查真实配对数据、原权重严格加载、非 Fre 一致性、B/C 张量一致性，以及两个输入的三组初始输出一致，不训练、不写实验文件。不会自动做 GPU batch8 峰值显存测试。

本地使用 `bash scripts/run_fre_reset_abc.sh`（batch2×累积4）。可显式传 `--init-ckpt` 指定完整 AFEM 组合起点，不是直接传官方 AdaIR 权重。
若 A batch8 显存不足，须在三组正式启动前统一改为 `--batch-size 4 --accumulate-grad-batches 2` 并使用新 tag，勿只改某组。

意外中断后，同一命令追加 `--resume`：跳过已完成组，恢复中断组的完整 epoch checkpoint/优化器，随后启动尚未训练的组。原有 tag 下不允许悄悄修改配置。

## 记录和判断

- `experiment_results/fre_reset_ablation/<tag>/<A|B|C>/`：configuration、initialization_load、initial_metrics、history、gradient_history、five_epoch_report、console.log。
- `experiment_checkpoints/<tag>-<A|B|C>/`：仅保留全任务平均最优和 last。
- history 的 `phase_epoch` 从1开始，权重文件 epoch 从0开始。
- 每5轮报告两组各5轮的平均趋势；只报告，不自动调整训练。B/C 每5轮对固定的10个去噪和10个去雨验证裁块进行干预，C 额外关闭可学习变换。
- 参考 PSNR/SSIM 是未重置的 AFEM 组合起点；不是官方 AdaIR，也不是公开测试集。
- 比较相同更新步数的 A/B/C，不只挑单轮峰值。初步结果值得继续时应换种子复核。
- A 优于 B/C 支持该数据预算下原结构更易重学；B≈C 提示可学习交互无增益；C 稳定优于 B 才支持机制贡献。
- 本实验控制数据差异和旧 Fre 预训练优势，但不能排除小数据集对不同结构学习需求的影响，不能代替全数据从零训练结论。

公开测试：

```bash
python -m experiments.fre_reset_ablation.evaluate \
  --ckpt experiment_checkpoints/fre-reset-abc-4090-v1-C/last.ckpt \
  --data-root /实际测试集目录 --tasks enhance denoise derain dehaze deblur \
  --max-images 0 --save-images \
  --tile-size 256 --tile-overlap 32 --tile-tasks deblur --tile-batch-size 1
```

可追加 `--intervention fixed_transform` 检查 C（单独的结果目录/名称，不能与 native 混用）。
