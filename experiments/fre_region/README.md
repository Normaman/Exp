# 三尺度频带条件化全局—区域协同 Fre（实验原型）

不是复用历史 Star/TKSA/专家模型，也不是已证明有效的新方法。只继承
`net/model_original.py`，复用现有独立 AFEM 算子。尚无该版本训练结果。

## 与流程图一致的结构

编码器、latent、解码器、refinement 保留原始 MDTA/GDFN。latent 后、fre1 前
放 **一个 AFEM**，不加 RFEM。三个 Fre 均保留 RGB 嵌入、软互补 FFT 掩码、
逆 FFT **取幅值**以及高/低频引导交叉注意力。L/H 是引导后的恢复特征，
不是严格的图像高低频重建分量。

新版在三个尺度 **删除** FreRefine 和 channel_cross_agg，替换为同构、
参数独立的 CooperativeAggregation：

1. 拼接 `[S,L,H]`，1×1 压缩，1×1＋深度卷积生成 Q/K/V。
2. 整图 Q/K 沿空间归一化，得到每头全局通道 logits `ZG`。
3. 以默认 8×8 特征窗口分区，区域 Q/K 得到 `Zr`；底部/右侧 padding
   不计入归一化、条件池化和有效输出。
4. `[S,L,H]` 的局部条件经卷积、区域平均、sigmoid，得到每区域每头 α。
5. `Ar = softmax((1−αr) ZG + αr Zr)`，`Ur = Ar Vr`，拼回后做 1×1 投影。
6. 保留原接口：`S' = para1 * P(U) + para2 * S`，没有额外零初始化 gamma。

各区域内仍共享通道矩阵，不是逐像素 k，也不是空间 N×N 注意力。默认窗口
对应输入约 64/32/16 像素三个尺度。窗口边界、全图/裁块统计差异仍需评估，
不能声称已经消除拼块问题。α 是自适应混合系数，不是退化置信概率。

## 五组开关

| arm | 变化 | 回答问题 |
| --- | --- | --- |
| control | 软频带＋瓶颈 AFEM，保留原 Fre 后半段 | 共同载体，不等于官方原模型 |
| global | 新联合 Q/K/V，但只用全局关系 | 收益是否只是新投影/容量 |
| regional_shared | 区域关系＋每头共享可学习混合系数 | 区域化是否有效 |
| feature_condition | α 只从 S 预测；Q/K/V 仍用 S/L/H | 普通特征条件是否足够 |
| proposal | α 从 S/L/H 共同预测 | 频带条件有无额外作用 |

四个新交互组拥有相同模块布局；不用的条件预测器/共享参数明确冻结，参数
报告区分 total/trainable，不能称五组参数严格相同。相同种子下，共享主干、
各尺度软频带以及四个新组共有投影初始化一致。训练始终联合五任务，噪声
只用 σ25，各任务采样概率 20%；推理无任务标签和 GT。

原始硬掩码在小裁块上可能为空。因此“官方 → proposal”的收益不能全部归因
于新交互；该机制贡献应主要由相同载体的 control/global/regional_shared/
feature_condition/proposal 对比支撑。历史含 Star/TKSA/RFEM 的最好权重不能
替代当前干净载体的对照。已有原版续训结果无需在本脚本中重跑。

## 本地离线入口（不会在编辑时启动）

默认只训练 proposal：官方原始权重初始化，压缩数据集，20轮，patch128，
batch2、累积4；3072 draws/轮＝1536 microbatches＝384 optimizer updates。
主干2e-6、保留 Fre 前端及 para1/2 2e-5、新模块5e-5，恒定峰值 LR，L1 only。
所有**有效主干**参数解冻。不自动早停或降 LR，每5轮报告趋势和条件干预。

```bash
bash scripts/run_fre_region.sh --dry-run
bash scripts/run_fre_region.sh
```

完整机制消融（不含官方原版续训）：

```bash
bash scripts/run_fre_region.sh --tag fre-region-ablation-v1 \
  --arms control global regional_shared feature_condition proposal
```

断点继续，参数保持与原命令一致：

```bash
bash scripts/run_fre_region.sh --resume
```

可以用 `--until-epoch 5` 分段执行，之后同一总轮数配合 `--resume` 继续。
这是真正恢复优化器、更新数和 RNG，不是仅加载权重开始新优化。

**替换并不与旧权重等价**，不执行隐藏的功能拟合，也不强制追平后才能训练。
会记录 original source 和新版 epoch0 的固定 holdout 指标，后续同时报告
相对官方来源的差值。追回初始化损失不应称为改进。旧混合改进权重会被拒绝，
不默默忽略不匹配键。

## 服务器从零训练

通过 `--from-scratch` 禁止加载预训练权重；不另做功能拟合。下面是配置示例，
不是已测显存/时间保证，也不等同官方训练协议：

```bash
bash scripts/run_fre_region.sh --from-scratch --tag fre-region-full-scratch-v1 \
  --train-root /实际路径/Train --epochs 150 --samples-per-epoch 12288 \
  --batch-size 8 --accumulate 2 --patch-size 128 --num-workers 8 \
  --lr 2e-4 --backbone-lr 2e-4 --new-module-lr 2e-4 \
  --warmup-epochs 5 --schedule cosine --min-lr 1e-6 --dry-run
```

先确认实际数据清单和显存，再删除 dry-run。`samples-per-epoch` 是固定采样
预算，不代表完整数据遍历；上述示例也**不保证完整数据已训练收敛**。
数据根目录会完整扫描，但每轮均衡有放回抽样。清单计数不证明来源正确或
不存在与测试集的内容重复。固定训练内 holdout 按干净图/场景分组；不会用
标准测试集选择 best。

## 最优/最后轮测试与图片

```bash
bash scripts/evaluate_fre_region.sh \
  --ckpt experiment_checkpoints/fre-region-v1-proposal/best.ckpt
bash scripts/evaluate_fre_region.sh \
  --ckpt experiment_checkpoints/fre-region-v1-proposal/last.ckpt
```

默认五任务完整标准测试集，σ25，保存图片，逐图落盘支持续测；GoPro完整611张，
仅 GoPro 使用256、overlap32分块，其余整图 FP32。结果路径自动按 arm/best/last
区分。`--data-root` 可覆盖测试集路径。分块结果不等同不分块，比较时统一协议。

推理因果干预可分别使用 `--intervention global_only / regional_only /
fixed_alpha / shuffle_condition`，并指定不同 `--result-name`。打乱发生在
**单张图内部的区域间**，batch1也有效；只有一个区域时无法进行位置打乱。
若关闭/打乱 α 几乎不影响结果，就不能宣称网络有效使用了局部条件。

仅保存 best、last（附优化器/RNG），不保存每任务最优和每轮权重。history
包含逐任务 PSNR/SSIM、原来源差值、学习率、α 分布和每5轮干预；这些是裁块
验证指标，最终结论仍需要独立测试集及图24/74结构 ROI 对照。
