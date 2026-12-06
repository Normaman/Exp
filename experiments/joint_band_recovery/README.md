# 四子带—空间联合恢复：完整 Fre 替换

这是继续改进恢复链路的单组 proposal，**不是重做 A/B/C 重置实验**。
默认只训练 `joint` 20轮，不启动旧实验、不改旧结果，不使用 StarIR 权重。

## 模块实际做什么

三个 `fre1/fre2/fre3` 均完整替换，参数各自独立。编码器、解码器、已有 Star 编码块、TKSA、瓶颈 RFEM/AFEM 从最佳 AFEM 组合权重加载。

1. 当前恢复特征 S 做固定 Haar 分解，得到 LL/LH/HL/HH。它们是特征坐标，不是已知干净纹理或退化标签。
2. 退化 RGB 抗混叠缩放到对应尺度，也做 Haar 分解。四个有符号 RGB 子带经共享局部编码器产生对应条件，不再计算原 FFT/软频带。
3. 当前子带与对应 RGB 条件共同产生 Q/K。四个子带的当前特征分别产生 V；V 不来自退化 RGB，也不做绝对值变换。
4. 在每个4×4子带窗口内，查询同时检索四子带、16位置，共64个候选。注意力为每头64×64的**子带—空间关系**，不是通道C×C关系，也不是仅4×4子带均值关系。
5. 用同一组 Q/K/V 分别进行普通窗口与移位2的窗口聚合，平均对齐后的结果。padding和循环移位边界不能作为错误参考。
6. 各子带读出头直接生成有符号更新系数，经固定逆 Haar 合成为 payload，接回原接口 `para2*S + para1*payload`。

没有旧 FreRefine、前端引导交叉注意力、末端 channel_cross_agg，也没有与新注意力并行的独立恢复器。所有新 payload 必须经过联合聚合。
没有可学习分析/逆分析互相抵消的路径、A-A0小差值因子、全局/区域alpha混合或专家路由。

它与历史 `band_interaction` 不同：旧实验是在双分支载体里处理L/H引导图、带内/带间两步注意力，并保留外部旧聚合；这版直接聚合当前恢复特征的四个Haar子带，三尺度整体替换Fre写回。
它仍借用了常见注意力和小波技术，不宣称首次提出子带注意力，也不预先宣称能区分雨纹与结构。

**只移除 Fre 中的 FFT 分频。整网并非完全无 FFT：已有 AFEM 和 Star 编码块可能仍有自己的频域运算。**

## 初始化安全

- 回到替换前最佳 AFEM 组合模型，不接着训练已损伤的 A20/B7，也不复用失败 lifting 权重。
- 三个尺度的原 `para1/para2` 均复制，保留其已校准的数值尺度，归入 retained 学习率组。
- 新子带读出层权重为0；外部 `para1` 保留原训练后的非零值，避免双零门控。
- 起点输出是 `source_para2*S`，不是恒等映射，不保证等价旧模型。没有教师拟合，没有永久旧恢复旁路。
- 首次反传只打开读出层；随后 Q/K/V 和 RGB 条件获得梯度。不能拿首步为零作为机制失败证据，也不能只看有梯度就认定机制有效。
- 在第一次真实优化前，完整评估固定370个验证裁块，保存PSNR/SSIM、未裁剪输出RMS/越界比例及三个Fre的输入输出RMS。
- 明显非有限输出或初始平均raw RMS>10 / 超95%输出越界，会在首次更新前报错。普通指标波动不自动停训，也不强求初始化完全追回原权重。

## 用户自己启动

服务器（默认batch8、累积1、patch192；此新算子尚未做4090峰值显存实测）：

```bash
cd /root/Exp
bash scripts/run_joint_band_recovery_server.sh --dry-run
bash scripts/run_joint_band_recovery_server.sh
```

本地：`bash scripts/run_joint_band_recovery.sh`，默认batch2、累积4。两者每轮均3072样本、384次优化更新。
五任务等概率采样，去噪只用sigma25，固定分组10%验证集，L1。
主干5e-6、保留模块/接口1e-5、新恢复模块5e-5，全量联合更新，恒定学习率，默认20轮=7680次更新。
每5轮比较最近两组5轮均值，只报告，不自动降学习率或按指标早停。

仅做CPU初始化检查，不训练：

```bash
bash scripts/run_joint_band_recovery.sh --audit-only
```

默认每任务1个固定裁块，供启动排错，不代表完整验证或机制有效。可用 `--audit-per-task 2` 扩大、`--audit-output /新的路径.json` 保存。

原生断点续训：

```bash
bash scripts/run_joint_band_recovery_server.sh --resume
```

只接受本组完整epoch保存的 last.ckpt，恢复优化器及采样轮次，不接受其他实验权重当作native断点。
终端直接显示进度并写console.log，不用nohup或管道。

## 记录与贡献诊断

结果：`experiment_results/joint_band_recovery/joint-band-recovery-4090-v1/`。
权重：`experiment_checkpoints/joint-band-recovery-4090-v1/`，只保存全任务平均最优与last。

- `initialization_load.json`：来源、非Fre权重和接口缩放hash、丢弃旧模块的键名。
- `initial_metrics.json`、`initial_scale_audit.json`：首次更新之前的完整初始化记录。
- `history.json`、`five_epoch_report.json`：每轮PSNR/SSIM、RMS、跨子带注意力质量、有效写回幅度、趋势。
- `gradient_history.json`：每轮首个反传的Q/K、V、读出层、条件编码器梯度；不是Adam更新幅度。
- 每5轮，在固定10个去噪和10个去雨裁块中测试 `no_cross`、`uniform_attention`、`identity_references`、`shuffle_condition`、`off`。

关闭算子导致变化，只证明模型依赖它，不证明它优于旧结构。关闭跨带连接、固定参考、打乱条件的影响，必须结合原生PSNR、结构区域与退化残留共同解释。
没有参考效果不能靠强迫注意力波动来包装；若普通聚合一样好，应承认新关系没有额外贡献。

未来需要训练消融时可以单独选择 `--arm intra --tag 新名称`，仅限制键来自同一子带、其余参数保持同构。**默认不会运行该对照，更不会排队重跑A/B/C。**

## 公开测试

```bash
python -m experiments.joint_band_recovery.evaluate \
  --ckpt experiment_checkpoints/joint-band-recovery-4090-v1/last.ckpt \
  --data-root /实际测试集目录 --tasks enhance denoise derain dehaze deblur \
  --max-images 0 --save-images \
  --tile-size 256 --tile-overlap 32 --tile-tasks deblur --tile-batch-size 1
```

支持 `--intervention no_cross` 等模式与 `--levels 1 2 3` 尺度选择。干预必须使用独立结果名，不能与正常结果混写。
