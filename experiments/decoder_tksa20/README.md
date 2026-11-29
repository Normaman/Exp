# 完整解码恢复路径替换：20处TKSA

本版本把三个Decoder阶段及Refinement的全部MDTA转换为TKSA。

| 阶段 | 数量 | 本版本 |
| --- | ---: | --- |
| decoder_level3 | 6 | TKSA |
| decoder_level2 | 6 | TKSA |
| decoder_level1 | 4 | TKSA |
| refinement | 4 | TKSA |
| 合计 | 20 | 全部TKSA |

Encoder三个尺度16个MDTA及Latent8个MDTA保持原注意力结构。
三尺度软频带、FreRefine、频率模块中的9个通道交叉注意力、GDFN和残差接口保留。
没有加入新的双分支/QuReC融合，便于单独检验完整解码路径稀疏化。
“完整替换”在此明确指完整Decoder+Refinement，不是全网络44个注意力块全部替换。

## 运行

只提供离线脚本，本次没有启动正式训练：

```bash
bash scripts/run_decoder_all_tksa.sh

# 仅打印和检查命令
bash scripts/run_decoder_all_tksa.sh --dry-run

# 由你显式运行的短GPU预检，不正式训练
bash scripts/run_decoder_all_tksa.sh --preflight-only

# 训练完成后测试并保存图片，默认完整GoPro
bash scripts/evaluate_decoder_all_tksa.sh
```

脚本已指向 `experiments.decoder_tksa20`，旧16处版本保留在
`experiments.multiscale_tksa`，旧结果与权重不修改。

初始化使用已完整测试的软频带＋单处TKSA最优权重
`soft-tksa-extension-v1-b2-soft-40-seed20261013/best-balanced.ckpt`。
保留原有 `decoder_level1.2.attn` 的完整TKSA；新增19个混合系数，继承对应MDTA的
QKV、深度卷积、温度及输出投影。第0步输出与载体相同；前1536次成功Adam更新
（4轮）从稠密过渡到全稀疏。此前16处硬替换已有明显初始化损伤，因此这里也不
把“第0步一致”解释为“完全启用后无损”。最终是否追回需训练验证。

共同配方：40轮恒定学习率，3072次抽样/轮，batch2、累积4、patch192、BF16，
每轮1536 microbatches / 384次更新。σ25去噪、去雨、去雾、去模糊、低光照各20%；
370个固定验证条件，选优时只计算σ25，不将三档噪声均分混入。
Decoder、Refinement、Latent（含down3_4）和频率模块解冻，其余Encoder冻结。
主干LR2e-6、频率LR5e-6、软截止头与TKSA混合参数LR5e-5。L1 only。
每5轮报告，不自动停训或降LR；仅保留一个完全稀疏的balanced-best及last。

新的实验目录为：

- 日志：`experiment_logs/decoder-tksa20-s25-m4-offline-v1-all-40-seed20261013/`
- 指标：`experiment_results/multiscale_tksa/decoder-tksa20-s25-m4-offline-v1/all/`
- 权重：`experiment_checkpoints/decoder-tksa20-s25-m4-offline-v1-all-40-seed20261013/`

共享采样/优化/验证框架通过独立入口复用，不编辑旧16处实验的模型或指纹文件。
新模型/检查点有独立20处版本标识；不能将旧16处checkpoint当作本版本的原生恢复。
训练中断后执行同一命令，只恢复本实验最新完整epoch的Adam、调度器、抽样位置和稀疏进度。
