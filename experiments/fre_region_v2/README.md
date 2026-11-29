# Fre-region V2：保留恢复值路径，独立验证区域关系与条件选择

这是对 V1 失败原因的修复实验，不是已经验证有效的新模块。不会修改 V1
代码、续训 V1 proposal 或复用其优化器。没有隐藏的功能拟合或自动开训。

## 实际结构

原 AdaIR 编码器/latent/解码器/refinement 的 MDTA/GDFN 保持不变。
latent 后、fre1 前保留一个 AFEM；没有 RFEM、Star、TKSA 或专家。
三个 Fre 都使用软频带，下面结构三尺度同构、参数独立：

```
RGB → 缩放/嵌入 → 软互补频带 → 原两路频率引导 → L/H
                                                     ↓
                                              原 FreRefine → F
当前恢复特征 S → 原 Q 投影                 F → 原 K/V 投影
                    ↓                            ↓
              全局关系 ZG + 区域关系 Zr ←─────────┘
                    ↓
          softmax((1−αr)ZG + αr Zr) × Vr
                    ↓
              原 output 投影 P
                    ↓
         S' = para1 × P(U) + para2 × S
```

保留并加载所有原 FreRefine、Q/K/V、深度卷积、温度、输出投影和 para1/2
权重。不再随机重建 V，也不删除或直接归一化恢复值中的共同/亮度成分。
条件组单独对 S/L/H 做通道 LayerNorm，经 1×1 压缩、3×3 深度卷积、GELU、
每头读出，再在有效窗口内平均、sigmoid 得到 α。条件只影响关系，不直接
改写 V。归一化用于条件分支，不能称为保留恢复值已经得到证明。

注意：仍是区域内共享的通道矩阵，不是像素级雨纹/纹理判别或空间参考检索。
初始 alpha 近0.5，不施加方差或置信监督，不强制它必须有差异。

## A/B/C（默认按顺序独立训练）

| 组 | arm | 意义 |
| --- | --- | --- |
| A | global | 同软频带+AFEM载体，只用原全局关系；检查恢复值路径 |
| B | fixed | 相同值路径，global/regional logits固定0.5混合；检查区域化 |
| C | condition | 相同值路径，归一化邻域条件生成α；检查条件选择 |

A 是这次新载体的必要机制对照，不是重跑官方原版续训。A 应在 FP32 下与
V1 的 **control** 载体数值接近，而不是与 V1 的失败 **proposal** 相同。
所有组共享相同原始权重/主干/频带/条件器初始化；A/B未使用的条件器明确冻结，
因此 total 参数相同，trainable 参数不同，不宣称严格同训练容量。

官方硬掩码和软掩码仍不同，不承诺 A 等价于官方权重的输出。每组正式训练前
记录原始来源和 epoch0 指标；先看初始化损伤，再看最终指标。替换仍然可能
降低性能，不能把恢复到原水平称为机制增益。

## 离线命令

服务器项目 `/root/Exp`，在已安装依赖的 Python 环境中：

```bash
cd /root/Exp
bash scripts/run_fre_region_v2.sh --dry-run
bash scripts/run_fre_region_v2.sh
```

可先独立做零步 CPU 检查，不使用GPU、不拟合、不更新参数；不指定 output
时只打印，不保存结果。manifest 可用已存在的训练内验证划分：

```bash
python -B -m experiments.fre_region_v2.audit_initialization \
  --manifest experiment_results/fre_region/fre-region-v1/manifest.json --per-task 1
```

它验证官方权重完整迁移，比较 A 与共同软频带载体，并报告各组相对官方来源
的初始化损伤。每任务1张仅供启动排错，不作为方法有效性的证据。

默认20轮/组，3072样本/轮，batch2、累积4、patch128：1536 microbatches、
384 optimizer updates。五任务等概率，有放回抽样；噪声仅sigma25，不保证
每轮覆盖每张图。采用与V1相同种子、训练内固定场景holdout、L1 only。
默认主干2e-6、保留Fre参数2e-5、真正新参数5e-5，恒定学习率，不自动早停。
所有有效主干解冻；不运行原版续训、不做教师拟合。

默认优先使用 `/root/autodl-tmp/data_reduced/Train`，否则使用项目的
`data_reduced/Train`；`--train-root` 或 `ADAIR_TRAIN_ROOT` 可覆盖。
`--from-scratch` 明确禁用加载官方权重，需另设足够预算和新tag，不能将默认
20轮视为完整数据从零收敛配方。

每5轮报告最近两组5轮均值；B/C分别在单个Fre尺度上干预global/regional，
C额外做固定/打乱条件。默认每任务抽查1个裁块，不等于全测试集因果结论。
记录每任务α分布、归一化注意力熵、聚合结果相对均匀通道平均的偏离、有效
payload/skip RMS。RMS比例不是能量贡献百分比，也不一定相加为1。

真正断点续训（恢复各组自己的优化器/RNG/更新数）：

```bash
bash scripts/run_fre_region_v2.sh --resume
```

队列会跳过已完成总轮数的组。想只做某组用 `--arms global`、`--arms fixed`
或 `--arms condition`。更改训练配方需用新tag；支持 `--until-epoch 5` 分段
执行，再以同总轮数和 `--resume` 继续。V1 checkpoint不能作为V2断点。

模型保存在 `experiment_checkpoints/fre-region-v2-{arm}/best.ckpt`、`last.ckpt`；
每组只保留这两个权重。指标位于 `experiment_results/fre_region_v2/fre-region-v2/{arm}`。

## 测试最优/最后轮（完整五任务，保存图片）

```bash
bash scripts/evaluate_fre_region_v2.sh \
  --ckpt experiment_checkpoints/fre-region-v2-condition/best.ckpt --data-root /实际测试集目录
bash scripts/evaluate_fre_region_v2.sh \
  --ckpt experiment_checkpoints/fre-region-v2-condition/last.ckpt --data-root /实际测试集目录
```

默认只对GoPro用256/overlap32分块，完整GoPro、不限制图片数，其他任务整图
FP32；测评协议在各组间必须一致。验证crop不等于测试全图结果。
支持 `--intervention fixed_alpha --intervention-scales 3` 等单尺度干预，
不同干预和tag自动使用不同结果目录。

判断路线：A若无法保持恢复，先查迁移/共同载体；B若没有稳定超过A，不优先
继续加大α预测器；C若不能超过B且打乱/固定条件无影响，不宣称条件机制有效。
后续是否替换FreRefine，等这个实验建立证据后再决定。
