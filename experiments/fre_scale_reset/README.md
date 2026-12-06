# 尺度安全的 Fre 内部替换：A/B/C v2

不修改或覆盖昨天的 `fre_reset_ablation`、配置、日志或权重；不从已损伤的 A20/B7 权重续训。
统一回到原始 AFEM-best26 组合起点。没有改用 StarIR 权重。

## 这次修正了什么

昨天三尺度 `para1=0, para2=1` 虽然让三组初始输出相同，却把预训练网络所需的小幅特征变成全幅特征。
这版三个尺度均复制原起点的 `para2`，`para1`统一初始化为0。起步的 Fre 输出为 **source_para2 × S**，不是恒等映射，也不保证完全等价原预训练模型。

| A | 软 FFT 分频 + 原引导注意力/FreRefine/末端注意力，内部全部重置 |
| --- | --- |
| B | 固定 Haar + 四个独立恢复器 + 新输出投影 |
| C | 与 B 共享初始恢复器/投影 + 可学习 P/U 分析及逆变换 |

A 保留当前起点的软频带定义，不是官方硬 MGB。保留 Star 编码器、TKSA、瓶颈 RFEM/AFEM 和其余编解码权重。
只复制三个 `para2`，不复制任何 Fre 内部算子、原输出投影或原 `para1`。B/C初始内部权重逐项相同。
三个组的非 Fre 权重、共有缩放、数据抽样/增强/噪声种子完全相同，初始输出一致。

共有 `para2` 是预训练参数，归入 retained 组1e-5；新内部算子与 `para1` 为5e-5；主干5e-6。全部活动主干联合更新。
没有永远冻结的旧恢复路径，没有永久保留旧 Fre 分支，没有教师拟合或蒸馏。零 `para1` 的首步内部零梯度是预期现象，后续应检查它是否打开。

## 训练和保护

- A→B→C各20轮，共60轮。每组每轮3072个抽样、patch192、有效batch8、384次更新；每组7680次更新。
- 压缩训练集，五类退化均匀采样，只训练 sigma25；固定分组10%验证集，当前370个裁块。
- 全部学习率恒定，L1；每5轮报告趋势，不自动降学习率或按指标早停。
- 每组第一次更新之前，完整评估370个裁块并保存 `initial_metrics.json`、`initial_scale_audit.json`。
- 保存未 clamp 输出的 RMS/越界比例、三个 Fre 输入输出 RMS、缩放和梯度。干预记录只采集原生输出的幅度，不混入干预输出。
- 非有限输出或初始平均 raw RMS>10 / 超95%输出越界，按明显数值异常阻止正式优化。这不是0.1dB一类性能门槛，不要求完全追回原指标。
- B/C每5轮对固定的10个去噪、10个去雨验证裁块做干预；C额外关闭可学习变换。
- 每组只保留全任务平均最优和最后权重；记录同轮比较，不把初始化审计当成机制增益。

## 用户手动启动

服务器：

```bash
cd /root/Exp
bash scripts/run_fre_scale_reset_abc_server.sh --dry-run
bash scripts/run_fre_scale_reset_abc_server.sh
```

本地：`bash scripts/run_fre_scale_reset_abc.sh`（batch2×累积4）。服务器batch8配置可在**三组共同开始之前**改为batch4×累积2；不要单改某一组。

只做CPU初始化检查（默认每任务2张，共10张，不创建优化器、不训练）：

```bash
bash scripts/run_fre_scale_reset_abc.sh --audit-only
```

完整370张初始化检查可加 `--audit-full`；CPU可能耗时。GPU空闲时可加 `--audit-device cuda`，有其他计算进程则拒绝占用。
可用 `--audit-output /新的报告路径.json` 保存审计，已有同名文件会拒绝覆盖。`--preflight-only`同样执行五任务初始化检查。

中断后：

```bash
bash scripts/run_fre_scale_reset_abc_server.sh --resume
```

只恢复本版的完整epoch checkpoint/优化器，跳过完成组后接着启动未训练组，不接受v1权重续训。

结果：`experiment_results/fre_scale_reset/<tag>/<A|B|C>/`。
权重：`experiment_checkpoints/<tag>-<A|B|C>/`。
终端原生进度条与 `console.log` 同步显示/保存；不使用nohup或管道。

## 公开测试

```bash
python -m experiments.fre_scale_reset.evaluate \
  --ckpt experiment_checkpoints/fre-scale-reset-abc-4090-v2-C/last.ckpt \
  --data-root /实际测试集目录 --tasks enhance denoise derain dehaze deblur \
  --max-images 0 --save-images \
  --tile-size 256 --tile-overlap 32 --tile-tasks deblur --tile-batch-size 1
```

这是新实验协议。初始化修复不等于新机制有效：仍需 C-B 同预算增益、关闭变换的贡献、多个种子和公开测试支持。
