# 频带约束的双分支残差恢复（第一版）

实现对应用户粘贴的架构：以修正分频的 AdaIR 为完整恢复路径，在 fre3 取得低、高频引导特征，添加单尺度图像残差。新增 RGB 路径只输出 Haar 的 LL 修正；局部细节路径预测 LH/HL/HH 修正。

主代码是 `model.py`。复用了项目已有的 Haar 分析/合成和独立实现的 KBA-inspired 分组核基算子，没有复制 KBNet 官方实现。低、高频 AFLB 特征不被称为图像小波系数；输出职责由真正的图像 Haar 系数约束。

## 结构

`y0 = fixed_frequency_AdaIR(x)`

`delta_rgb = final_RGB_head(decoder_feature, pack(x), pack(y0))`

`delta_LL = Haar_LL(delta_rgb)`

`Q_l = P_l(F_l), Q_h = P_h(F_h)`

`A = softmax(phi(concat(Q_l, Q_h)), bases)`

`delta_details = output(KBA(Q_h, A))`

`output = y0 + inverse_Haar(delta_LL, delta_details)`

默认 `F_l,F_h` 为 `B×96×H/2×W/2`，投影宽度 24、核基 8、分组 4、核大小 3×3；细节头输出 9 通道，按 RGB 各自的 LH/HL/HH 排列。系数混合线性卷积核的响应，等价于位置相关核聚合，避免构造大型 unfold 张量。

两个新增输出头均零初始化，其他新层正常初始化；没有再增加零乘法门，输出头先获得梯度、随后系数预测器和核基获得梯度。模型初始输出严格等于共同 baseline。

Haar LL 限制只作用于新增 RGB 路径，AdaIR 主路径仍执行全频恢复。一级 Haar LL 合成在 2×2 内是常数，需观察训练后的块状伪影；若出现，再单独比较平滑小波，不能预设 Haar 一定有效。

## 六组对照

| 名称 | 新增残差路径 | 主要比较 |
|---|---|---|
| baseline | 无 | 同预算继续训练本身的收益 |
| rgb | 单尺度完整 RGB 修正 | RGB 修正的作用 |
| coarse | 同一个 RGB 头，仅保留 LL | coarse − rgb：输出频带限制 |
| conv | LL＋固定局部卷积的细节修正 | conv − coarse：局部细节分支 |
| high | LL＋只以高频信息生成系数的 KBA | high − coarse：高频条件局部聚合 |
| joint | LL＋低、高频联合条件 KBA | joint − high：低频上下文；joint − conv：自适应聚合 |

`high` 和 `joint` 参数量、初始权重、所有层接口完全一致。`high` 将第一路投影输入由 L 换成 H，保留全部有效参数，确保不读取 L。固定卷积细节分支在 C=96 时为 16,689 参数，KBA 为 17,057，差约 2.2%，并非严格同参。

本实验的 `rgb` 是单尺度匹配对照。此前最优的 `state_rgb` 具有三阶段提案、反馈、carry、深监督和修正辅助损失；不能将它的历史指标直接当作本实验 `rgb` 对照，也不将其完整权重混入新结构。

## 一条指令

在当前 GPU 训练结束后运行：

```bash
bash scripts/run_band_residual_study.sh
```

依次训练六组，再用每组验证集选择的 best-macro 检查点和共同初始 baseline 做配对测试，保存 PNG。每完成一个退化/模型就更新 `test_metrics.csv`、`comparisons.csv`。重新执行相同命令会跳过完成组、恢复 last、继续逐图评测；首轮没有检查点的中断保留并使用 retry 名称。

默认共同起点是已训练的修正分频 baseline：

`experiment_checkpoints/state-restoration-state-v1-memfix-baseline-15-seed20261013/best-macro-012-0.0789.ckpt`

每组额外训练 15 轮，3072 样本/轮，192 裁块，microbatch=1、累积 8，384 次优化器更新/轮。沿用 seed=20261013 的场景级 10% 验证划分、uniform_restoration 采样。复用 epoch-addressed 的采样/增强流，完成轮次的断点恢复会从正确的数据轮次接上。加权有放回采样仍不保证每轮覆盖所有原图。

解冻 Decoder＋Latent＋有效频率模块，编码器冻结，0.12 soft cutoff 固定。峰值学习率：主干 2e-6、频率模块 5e-6、新分支 1e-4；384 次更新由各组峰值的 10% 线性升至峰值，随后 cosine 衰减至 10%，实际组学习率会记录。所有组只使用最终图像 L1，验证得分为五任务平均增益减回退惩罚，参考同一个固定初始 baseline；只保存 last 和一个 best-macro，不保存单退化最佳权重。

测试顺序：低光照、三档去噪、去雨、去雾、去模糊。默认每个条件最多随机 100 张：LOL15、BSD68×3、Rain100L100 完整，SOTS/GoPro 各随机100。seed=20261020，样本清单保存在 `test_sample_manifest.json`，所有模型使用相同配对。GoPro 与原随机100策略一致，按 tile256/overlap32 推理；测试抽样不取排序前100。需要全量 SOTS/GoPro 时使用新 tag 并加 `--max-test-images 0`。

```bash
# 只查看命令，不创建结果目录、不运行训练
bash scripts/run_band_residual_study.sh --dry-run

# 分开训练和评测时保持 tag/arms/budget/抽样配置一致
bash scripts/run_band_residual_study.sh --phase train
bash scripts/run_band_residual_study.sh --phase evaluate

# 四组先导验证，保留 rgb/coarse 以检查 LL 约束；其后用另一 tag 补齐六组
bash scripts/run_band_residual_study.sh --tag band-residual-pilot --arms baseline rgb coarse joint
```

不要同时启动本队列和已有 GPU 实验。入口会检查现有实验进程及工作区锁；dry-run 不受此限制。已完成的正式实验不在对话中启动。

## 先做旧 RGB 的末级子带诊断

```bash
python -m experiments.band_residual.audit \
  --ckpt experiment_checkpoints/state-restoration-state-v1-memfix-rgb-15-seed20261013/best-macro-014-0.0823.ckpt \
  --output experiment_results/band_residual/old_rgb_final_band_audit \
  --max-per-task 20 --device cuda
```

每个条件最多20个固定验证裁块，输出原末级修正、LL-only、detail-only、关闭末级修正的逐图 PSNR，以及四子带修正能量和未裁剪 MSE 增益。去雨/去噪若 LL-only 优于完整修正、且细节子带 MSE 增益为负，才支持“末级高频修改可能有害”的假设。这里保留前两级旧 RGB 修正和反馈，不能将此结果解释为整个 RGB 机制的因果效果；使用的是检查点选择 holdout，也不能替代独立测试。

训练后可将 `--ckpt` 换成本实验某个 native best-macro 检查点，同样测量 coarse-only/detail-only/完整两分支。输出文件使用清单校验并支持续跑。

首次 CPU 诊断已运行：每个条件5个固定验证裁块，共35个，结果在
`experiment_results/band_residual/old_rgb_final_band_audit_5pertask/summary.csv`。
去雨末级完整修正相对关闭该修正为 −0.002353 dB，LL-only 也为 −0.002353 dB，detail-only 约 +0.000002 dB。这批裁块没有支持“末级 RGB 的高频修正导致去雨回退”，单纯 LL 限制的收益可能有限。这个诊断仅针对旧模型的最后一个修正头，不能解释整个 RGB 模型与官方模型的差异；新增局部细节分支及联合条件仍需要重新训练和配对消融。

## 实现验证

```bash
python -m pytest tests/test_band_residual.py -q
python -m experiments.band_residual.check --device cpu --size 192 \
  --output experiment_results/band_residual/implementation_check.json
```

包含 Haar 系数排列和可逆性、非零分支的频带约束、六组真实初始化一致性、BF16 两步梯度、低频信息排除对照、容量及随机流匹配、完整原生检查点检查、训练范围、优化器/调度器恢复和测试随机抽样。实现通过不代表 PSNR 已提升；核心假设仍需要六组实验及逐图诊断支持。
