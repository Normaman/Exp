# RGB＋单尺度局部频带聚合实验

本实验从已完成的 RGB 最优模型继续训练，在 `fre3.frequency_refine` 中补充局部高频恢复。保留 RGB 三阶段修正、状态传递与反馈。没有专家、任务分类或路由损失。

## 一条命令

在项目根目录、`dl` 环境运行：

```bash
bash scripts/run_rgb_kba_study.sh
```

默认串行训练四组，每组**额外 15 轮**，随后测评并保存 PNG。同一命令可恢复已完成 epoch 的训练和逐图片测评进度。每组只保留滚动的 `last.ckpt` 和一个最优权重；新文件写入独立目录，已有权重和结果不变。首轮未完成的运行会保留，并另建 retry 运行。

当前默认使用 `batch=2、累积=4`，默认 tag 为 `rgb-kba-v1-b2`；每轮进度条是 1536 批。此前 `rgb-kba-v1` 的 `batch=1、累积=8` 记录独立保留，不能混用。若有其它程序占用显存，可用 `--tag rgb-kba-v1-b1 --batch-size 1`；累积次数会自动变为 8。

2026-10-22 修复了训练完成后的参数核验报错：Lightning CSV 日志使用初始化参数快照，原实现只更新了运行时参数，导致 YAML 漏掉 `kba_haze_tolerance` 和 `kba_selection_version`。现使用 `save_hyperparameters` 同步两种记录。已完成 control 的 YAML 已依据原 checkpoint 补齐，权重未改写；修复和代码指纹更新记录在结果目录的 `metadata_repair_20261022.json`。再次运行同一指令会跳过已完成 control，继续其余三组。

```bash
# 仅查看将要执行的指令；不会开始训练或创建实验目录
bash scripts/run_rgb_kba_study.sh --dry-run

# 也可以先完成训练，再集中测试
bash scripts/run_rgb_kba_study.sh --phase train
bash scripts/run_rgb_kba_study.sh --phase evaluate

# 从已有结果重新生成报告，不启动训练或推理
bash scripts/run_rgb_kba_study.sh --phase report
```

默认起点为：

`experiment_checkpoints/state-restoration-state-v1-memfix-rgb-15-seed20261013/best-macro-014-0.0823.ckpt`

指定其它 RGB 权重请同时使用新的实验 tag，例如 `--tag rgb-kba-v2 --init-rgb PATH`。改变轮数、实验组、代码或数据列表也需要新的 tag，防止混用结果。

## 四组实验

| arm | 新增内容 | 相对继续训练对照新增参数 |
| --- | --- | ---: |
| control | RGB 同预算继续训练 | 0 |
| conv | 低高频拼接后经过普通局部卷积，修正高频 | 19,752 |
| cross | 低高频联合预测局部核系数，对高频做 KBA | 20,360 |
| high | 仅高频预测局部核系数，对高频做 KBA | 20,360 |

`cross` 与 `high` 使用完全相同的参数形状、初始参数和计算图结构；`high` 的条件输入为 `[H,H]`，因此不含低频信息。普通卷积对照与 KBA 的新增参数相差约 3%，计算量并未严格匹配，报告性能时应同时考虑开销。

跨频带更新为 `H' = H + P(KBA(psi(H), softmax(phi([L,H]))))`，然后由原 `FreRefine(L,H')` 融合。新增投影 P 初始化为零，因此四组加载初始 RGB 权重后输出一致。零初始化只保证起点一致，训练后是否保住去雾需由验证和测试确认。

KBA 的依据是 [KBNet](https://arxiv.org/abs/2303.02881) 的逐位置核基组合思想。本实现为独立的 PyTorch 分组卷积实现，采用 24 通道隐层、8 个核基、4 组、3×3 邻域和 softmax 系数；不是原版 `KBBlock_s`，不复制官方自定义 backward。它通过先计算核基响应再混合避免大尺寸动态核张量；这在当前线性核聚合下与逐像素组合卷积核等价。

## 公平性与验证集选模

四组从相同 RGB 权重加载模型参数，重新初始化优化器和学习率调度；各组追加相同更新次数。沿用 seed=20261013、场景级 10% 验证划分、`uniform_restoration`、192 裁块、3072 样本/轮、microbatch=2、累积=4、FP16 mixed、2 个 worker。每轮 1536 批、384 个优化器更新，15 轮合计每组 5760 次。验证 microbatch 仍为 1。

Decoder＋Latent 和三个频率模块参与训练，编码器冻结；频带截止参数维持固定。预训练 RGB 状态分支继续训练。主干 LR=2e-6，预训练频率及 RGB 状态分支 LR=5e-6，新增局部模块 LR=1e-4；两轮预热。四组保持相同 RGB 损失：最终 L1＋0.1 中间监督＋0.05 Haar 修正监督。

验证参考是冻结的**初始 RGB 模型**。保存最优权重时，先要求去雾验证 PSNR 相对该参考不低于 −0.02 dB，再按照去雨与三档去噪平均收益、扣除各条件回退惩罚评分。三档去噪先平均，再与去雨等权，避免噪声条件数量决定目标。`val_haze_feasible` 标记是否满足去雾约束；`val_focus_improved` 标记去雨和平均去噪是否均提升。若所有 epoch 都不满足约束，仍保留一个诊断权重，其标记为 0，不能称为成功结果。

这个 0.02 dB 是预先设定的**验证裁块**容差，不代表测试整图一定不退化。测试集不参与选模。低光照、模糊仍参与训练及验证回退检查。

## 测试和结果

顺序为低光照→去噪→去雨→去雾→去模糊。LOL 全部 15 张、BSD68 每档 68 张、Rain100L 全部 100 张、SOTS 全部 500 张；GoPro 复用此前 seed=20261020 的随机 100 张及其 manifest，使用 256 tile／32 overlap。噪声、裁剪和指标沿用统一测评器，测试默认 FP32。

初始 RGB 的旧结果仅在权重、共享代码、数据、噪声及测评设置全部匹配时复用；否则在新目录补测。每完成一个条件会原子更新汇总 CSV。中断时逐图片指标和 PNG 已由统一测评器保存；继续同一命令即可恢复。

结果位于 `experiment_results/rgb_kba/rgb-kba-v1-b2/`：

- `test_metrics.csv`：每组各测试条件的 PSNR、SSIM。
- `comparisons.csv`：相对初始 RGB、同预算 control 的逐图配对差异，以及 cross−conv、cross−high；含胜负张数和按图 bootstrap 的 95% 区间。
- `validation_summary.csv`：所选 epoch、去雨／去噪收益和去雾约束状态。epoch 从 0 开始。
- `evaluations/`：逐图片指标、PNG 与恢复进度。
- `suite_manifest.json`：权重、代码、数据列表及配方指纹。

解释结果时，先看 cross−control 排除额外训练收益，再看 cross−conv 评估自适应聚合，最后看 cross−high 评估低频条件。BSD68 每档重复使用同一组场景，置信区间按各条件分别解释；单 seed 和小训练集不足以证明完整论文结论。

旧 baseline 只有最终 L1，而 RGB 另有中间及修正监督，因此旧 RGB−baseline 衡量的是整套方案。这里所有新增组共用 RGB 监督，才能更清楚地隔离局部算子作用。

## 实现检查

已检查核基混合与显式逐位置卷积的一致性、梯度、RGB 权重迁移、原生权重往返、初始化输出一致性、训练参数分组、混合精度、Lightning 最优权重保存与优化器恢复、PNG 测评恢复，以及串行队列。

```bash
python -m pytest -q tests/test_rgb_kba.py tests/test_restoration_state.py tests/test_checkpoint_policy.py

# 仅随机合成输入的前向／反向检查，不读取训练数据或保存训练权重
python -m experiments.rgb_kba.check \
  --ckpt experiment_checkpoints/state-restoration-state-v1-memfix-rgb-15-seed20261013/best-macro-014-0.0823.ckpt \
  --batch-size 2 --accumulation 4
```

本机 RTX 4060、192 裁块的合成检查，包含常驻的冻结 RGB 验证参考、AdamW 状态、梯度累积和 FP16 梯度缩放。预热 1 个完整更新周期后测量 2 个周期：

| cross 配置 | 每次参数更新耗时中位数 | 训练峰值已分配显存 | 验证峰值已分配显存 |
| --- | ---: | ---: | ---: |
| batch=1，累积=8 | 1.567 秒 | 3216 MiB | 706 MiB |
| batch=2，累积=4 | 1.328 秒 | 5911 MiB | 706 MiB |

四组 batch=2 均通过，最高训练峰值约 5914 MiB。合成短测不包含图像读取、正式验证集循环或权重落盘，不能直接当作完整 epoch 提速承诺；这些数字也不是 GPU 总占用。原始记录位于 `experiment_results/rgb_kba_checks/batch1_validation.json` 和 `batch2_validation.json`。

未通过修改每轮样本数、有效 batch 或裁块尺寸提速；网络结构和解冻范围也保持一致。不同 microbatch 的混合精度数值路径可能有微小差异。
