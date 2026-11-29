# StarIR式跨频带交互替换

主线是替换 `fre3.frequency_refine` 的交互核心，不修改FFN。
前一版StarIR DFFN、旧专家以及当前V实验均保持原样，不组合到本实验。

## 新交互

官方StarModule参考代码和MIT许可固定在 `third_party/starir_reference/`。
本实现将官方单输入的两段投影分别接到两个输入：低频引导特征L生成频率分支Q，
高频引导特征H生成空间分支V；随后执行局部8×8频率响应、归一化、
空间深度卷积门控、两路乘法，以及官方的通道调制和输出投影。
不使用旧Star专家中额外的 `1+CMU` 改写。

当L=H且窗口完整时，该两输入算子退化为官方StarModule；测试比较输出和梯度。
频率响应参数仍由所有输入共享，输入适应性来自两路特征的交互，不是动态频率核或专家路由。

新聚合为：`R(L,H) = .5*(L+H) + Operator(L,H)`。
保留原FreRefine的最后1×1投影以对接已有特征坐标，原来的高到低空间门控和低到高全局通道门控，
在完全替换后的原生推理中不再执行。
L/H是频率引导挖掘后的学习特征，不能直接命名为干净低频或退化高频。
原输入频带掩码、频率交叉注意力、其它尺度、所有GDFN均不变；原硬掩码的空低频行为也未混入修正。

## 对照和训练预算

| arm | 交互 | 新增活跃参数，C96 |
| --- | --- | --- |
| star | 双输入Star空间—频率乘法和通道调制 | 43584 |
| conv | 拼接L/H，普通1×1瓶颈＋7×7深度卷积＋1×1投影 | 43473 |
| original | 完全原版FreRefine | 0 |

star/conv参数相差111个，约0.25%；容量接近不代表计算量相等。
两组都使用相同的 `.5*(L+H)` 基底、原输出投影、训练预算和迁移过程，没有凑数的闲置新参数。

默认只跑star和conv，沿用你已有的同预算原模块结果；保留original入口，以便需要严格重新对齐时运行。
复用的原版结果必须核对相同数据划分、裁块、采样预算、解冻范围、学习率和选优方式。

```bash
bash scripts/run_star_fusion.sh
```

默认每组从官方AdaIR权重出发，40轮；3072个采样/轮、1536 batch/轮、384次更新/轮；
batch2/累积4、crop192、BF16、seed20261013、original_profile、固定约10%场景验证划分。
解冻Decoder＋Latent＋原频率模块，编码器冻结。最终L1损失，无额外拟合或辅助KL。
主干2e-6、频率模块5e-6、新模块5e-5，全程恒定，不自动降学习率或提前停训。
该入口是当前缩减集微调实验，不是4090完整数据集从零训练方案。

如需三组完整同预算重跑：

```bash
bash scripts/run_star_fusion.sh --arms star conv original
```

## 迁移和最终结构

新交互不能直接加载旧门控的功能，因此初始使用原交互，前1536次实际成功更新
（默认4轮）线性混合到新交互，alpha从0到1。学习率不随此过程变化。
迁移阶段输出 `proj((1-alpha)*Legacy(L,H) + alpha*R(L,H))`；之后为 `proj(R(L,H))`。
原门控参数在star/conv中冻结，仅用于临时桥接、诊断与完整恢复；共享输出投影始终参与学习。
完全替换后原生推理不计算旧门控，因此不是永久保留旧模块的并联增补。
旧门控少量参数仍随checkpoint保存，用于恢复和诊断，不能宣称它们已从存储中删除。

初始alpha0严格保持官方输出；alpha1时不保证新交互精度不下降。4轮是可配置迁移预算，并非经实验确认的最优值。

star/conv的最终best只从alpha1验证阶段选取，避免把早期混合结构当作最终新方法。
每轮的完整验证指标仍会保存，迁移期只是不参与最终best；没有额外任务门槛或回退惩罚。
第4轮末首次达到alpha1，第5轮开始全程使用新结构训练。
五轮汇报只对齐完全替换后的完整窗口，避免将迁移期追回误当作新结构稳定上涨。

## 观察点

所有组每轮都测相同固定570个验证条件、相同192中心裁块和固定噪声。
记录去雨背景结构、受雨影响区域，以及去噪平坦/边缘/弱纹理误差；它们只是诊断代理，不进入损失。
选优仍按五任务平均PSNR增益，三档噪声先平均。
训练额外记录新交互、频率响应、空间门控、通道调制和共享投影的梯度范数，以及有效修正RMS。
实际权重的合成检查中，Star分支初始梯度比普通卷积小；非零梯度只证明通路可训练，不能说明其贡献充分。
这些记录不改变梯度、学习率或选优规则，也不将单个合成样本的梯度当作真实去雨收益证据。

每5轮在完全替换后，对每个雨噪条件固定hash抽取8个验证样本：

- original干预：把新交互临时换回冻结旧门控，输入与当前投影不变；这不等于独立训练的原版对照。
- shuffle_low干预：打乱低频引导特征的空间对齐，观察恢复是否依赖正确条件。
- identity_frequency干预：仅star，将频率响应设为单位，保留空间分支及其交互，观察学习频率响应的贡献。

`delta_psnr = intervention - native`，正值表示干预更好。干预不是选优标准，打乱输入的损失也不自动证明语义分离。
重点检查star是否超过conv/原版、雨纹残留与背景结构损伤是否同时减少、其它退化是否回退。
原始非重叠8×8窗口仍可能产生边界伪影，需要检查；正确padding不能保证训练后无伪影。
这是一项完整交互替换原型，不是完整StarIR网络，也不能提前认定论文新颖性或性能收益。

## 预检、恢复和评测

当前训练不会被脚本自动停止。GPU空闲后启动；首次自动进行短合成GPU梯度/显存预检，
使用alpha1的完整替换路径和一次可丢弃Adam更新，不保存训练权重。

```bash
bash scripts/run_star_fusion.sh --dry-run
bash scripts/run_star_fusion.sh --preflight-only
```

重复训练命令按实际进度选择last或更新的完整best，保留Adam、调度器、迁移进度、原生训练循环与数据epoch。
迁移早期还没有best时允许从完整last恢复。每组只保留last和一个符合最终结构的验证最优。
改变训练设置或源码时使用新tag，防止混用实验。

```bash
bash scripts/evaluate_star_fusion.sh
```

默认测训练过的star/conv两组验证最优，保存PNG；LOL、BSD68、Rain100L、SOTS及GoPro全部完整评测。
FP32原生推理，仅GoPro按256/32分块。每张图保存进度，每种退化完成后更新汇总。
测试入口拒绝尚未完成替换的混合checkpoint。测试图24/74仅作事后诊断，不用于训练或选优。

```bash
bash scripts/evaluate_star_fusion.sh --arms star --tasks enhance denoise derain
bash scripts/evaluate_star_fusion.sh --gopro-samples 100
bash scripts/run_star_fusion.sh --phase all
bash scripts/run_star_fusion.sh --phase report
```

结果目录 `experiment_results/star_fusion/star-fusion-v1/`；权重目录
`experiment_checkpoints/star-fusion-v1-{star,conv,original}-40-seed20261013/`。
汇总为validation_comparison.csv和test_comparison.csv，验证汇总只选完全替换后的权重。
