# 全 Decoder 尺度 TKSA＋软频带，五任务 σ25 续训

从已经完整测试的 `soft-tksa-extension-v1-b2-soft-40-seed20261013/best-balanced.ckpt`
开始新的40轮实验。保留 fre1/fre2/fre3 的已训练软频带与原有
`decoder_level1.2.attn` TKSA。

这里的“全尺度”明确指 **三个 Decoder 分辨率尺度，每个尺度的所有注意力块**：

| 阶段 | 分辨率 | TKSA 块数 |
| --- | --- | --- |
| decoder_level3 | H/4 × W/4 | 6 |
| decoder_level2 | H/2 × W/2 | 6 |
| decoder_level1 | H × W | 4 |

共16个 TKSA，原来已有1个，因此新增15个。Encoder、Latent、Refinement 的注意力
结构保持原样；各块 GDFN 保留。每层独立学习四种通道稀疏比例的混合系数；不是
空间注意力，也不是任务动态路由。没有加入 RGB 分支、专家或 QuReC。

## 训练任务和抽样

只训练五种条件：`denoise_25 derain dehaze deblur enhance`。
不构造 σ15、σ50 训练样本；验证也只使用这五种条件，共370个固定裁块。
默认五任务等概率抽样，每种20%。不把原三种噪声任务合计43.3%的份额直接给σ25，
也不按仅删除两个噪声档位后的原始质量重新归一化。每轮依旧3072次有放回抽样，
不能保证每轮覆盖每张图。场景划分、192中心验证裁块、固定验证噪声与原实验一致。
各任务每轮期望约614次，实际数量随抽样波动。每任务内部按样本均匀抽取。
`--five-task-profile preserve_family` 才显式保留原家族份额（σ25约43.3%），仅作可选对照，
请使用新tag；默认是 `uniform_five`。

σ25-only 模型不应未经测试就声称保留了 σ15/50 的能力。原先三噪声平均分与现在
σ25-only 验证平均分不能直接比较；与历史模型比较时应在同一测试任务集合下重算。
新实验同时改变结构与噪声训练分布，只有同 `uniform_five` 数据设置的单尺度对照，
才能把收益归因于多尺度TKSA。仅与旧最优权重比较属于整套方案比较。

## 初始化与优化

新层复制原注意力的 QKV、深度卷积、温度和输出投影，新增混合系数初始化为等权；
第0步新层仍执行原稠密注意力，输出与载体严格相同。原有 TKSA 始终保持完全启用。
首384次成功 Adam 更新将新增15层连续迁移到完全稀疏，不改变学习率。

Decoder＋Latent（包括 down3_4）＋频率模块解冻，其他 Encoder 冻结。
LR：主干2e-6、频率5e-6、混合系数及软频带截止头5e-5，恒定，无自动降LR或停训。
训练 L1 only。任务分布和结构改变，因此这是从最优权重开始的**新续训实验**，
首次建立新的 AdamW 状态，不伪装成旧运行的原生恢复；本实验中断后则完整恢复其
Adam、调度器、数据序列和稀疏进度。

40轮，patch192，batch2，累积4，有效batch8，BF16，2个数据worker。
每轮1536个microbatches、384次更新，40轮共15360次更新。
使用非重入激活检查点控制多层 TKSA 训练显存；可能增加重计算耗时，吞吐以实测为准。

## 命令

```bash
# 默认只训这一组；先做GPU/真实采样预检，随后启动离线长训
bash scripts/run_multiscale_tksa.sh

# 仅检查命令，不训练、不写配置
bash scripts/run_multiscale_tksa.sh --dry-run

# 仅做短GPU预检，临时参数不保存，不正式训练
bash scripts/run_multiscale_tksa.sh --preflight-only

# 中断后执行原命令，自动选择最新完整原生checkpoint恢复
bash scripts/run_multiscale_tksa.sh

# 测试最优权重：σ25去噪＋其余四任务，保存PNG，默认完整GoPro
bash scripts/evaluate_multiscale_tksa.sh

# 可选的同σ25五任务、同预算单层TKSA对照，不默认启动
bash scripts/run_multiscale_tksa.sh --arm single
```

启动器不终止已有训练/评估；若检测到冲突会退出。
每轮打印并保存五任务绝对PSNR/SSIM及相对官方权重的变化，每5轮打印两组完整5轮均值。
最优按五任务等权平均ΔPSNR选取，无去雾门槛、回退惩罚、单退化最优权重。
仅保留完全稀疏的 balanced-best 与 last；每轮验证，本实验不靠测试集选模型。

输出：`experiment_results/multiscale_tksa/multiscale-tksa-s25-v1/all/`。
权重：`experiment_checkpoints/multiscale-tksa-s25-v1-all-40-seed20261013/`。
与老实验独立目录，不修改其模型、训练入口、权重或结果。
