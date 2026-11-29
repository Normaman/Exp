# 第二版贡献监督的提速续训

```bash
bash scripts/resume_reference_recovery_fast.sh
```

从原 `reference-recovery-v2-contribution-40-seed20261013/last.ckpt` 的完整第20轮续训第21–40轮。
未保存的第21轮进度重跑。不会从官方重新初始化，不重置Adam状态、scheduler、数据epoch或更新计数。
40轮总上限、恒定学习率、1536个batch/轮、累积4、BF16、采样和辅助监督目标都保持原设置。
首个新完整epoch后会生成提速目录自己的last，重复同一命令从它继续。

这是独立执行入口，原文件和原结果保持可追溯；后续续训使用上面的新命令。

## 提速内容

1. 正常反向时捕获dL/dA，省去单独穿过下游Decoder的梯度计算。
2. on_before_backward在Lightning清零后记录路由梯度快照；on_after_backward求出本batch重建梯度。
3. 辅助头仍测量原始梯度范数并保留10%上限。BF16中再做一次已加权辅助反向，
   避免直接缩放已舍入梯度改变原有数值。辅助梯度按累积系数加入，主干不接受辅助更新。
4. 缓存固定候选索引与边界掩码，默认32MiB上限，不进入state_dict。
5. 保留较大参考值聚合的激活重计算，匹配分数图保留激活以减少重复小算子调度。

现仅验证单GPU、BF16/FP32且累积4；没有改变候选数量、空间分辨率、监督频率或梯度上限。
日志里的train_loss仍是重建加实际加权辅助值；Lightning反向先走重建，再注入路由辅助梯度。

## 校验与预算

GPU短基准使用下一轮真实训练采样的4个batch，原实现和提速实现均从同一权重和Adam状态克隆。
只对克隆做一次虚拟更新，不保存训练权重；记录梯度、参数更新、Adam矩和显存。
报告在 `experiment_results/reference_recovery_fast/preflight/benchmark.json`。
它测量的是短窗口，不是整轮耗时，也不能保证未来所有GPU运算逐bit相同。

准备时逐项确认state_dict、optimizer_states、lr_schedulers、loops、epoch、global_step和实际更新计数完全一致。
原第17轮最优文件复制到新目录，重定位最优回调路径，继续沿用其分数，不丢失既有best。
前20轮验证和干预记录复制到新报告目录，后续五轮窗口可以跨续训边界比较。
旧last、旧best和原报告不会被新回调删除。

```bash
bash scripts/resume_reference_recovery_fast.sh --dry-run
bash scripts/resume_reference_recovery_fast.sh --prepare-only
```

这两项不训练。准备完成后源checkpoint和执行源码都有校验；不要用旧入口覆盖原last或修改已钉住的代码。

## 文件位置

- 权重：`experiment_checkpoints/reference-recovery-v2-contribution-fast-v1-40-seed20261013/`
- 报告：`experiment_results/reference_recovery_fast/reference-recovery-v2-contribution-fast-v1/`
- 日志：`experiment_logs/reference-recovery-v2-contribution-fast-v1-40-seed20261013/`

训练完成后测新目录的全局最优，默认保存图片、GoPro全量：

```bash
bash scripts/evaluate_reference_recovery_fast.sh
```

如旧第17轮仍是最佳，新目录保留的也会是那份权重，不会强行选较差的新轮次。
