# 双编码器内部的StarIR替换实验

实现StarIR空间—频率恢复核心，替换编码器B全分辨率阶段的内容/参考算子。
仍只有两条编码分支，在H、H/2、H/4融合，最终由原共享Decoder输出图像。
既有`highres_structure`窗口匹配版、`cross_scale_encoder`训练和最优/最后轮测试入口均保持原样。

## 接入位置与计算

编码器B：RGB → 浅层全分辨率特征24通道 → **StarCore** → 学习特征 → 原H/2、H/4、H/8下采样。
保留原RGB三通道和21个学习通道的接口，B0→A0融合及新特征到B首级下采样的投影均初始化为零，
使初始恢复功能等于同一份训练好的cross权重。全分辨率特征同时影响细尺度融合与后续多尺度编码。

StarCore采用官方StarBlock的两次残差更新：

1. LayerNorm后，StarModule将特征投影为两路；Q进行局部8×8 FFT、可学习频率响应及归一化，
   V进行空间深度卷积门控，两者相乘，再执行官方原始通道调制和输出投影。
2. 第二次LayerNorm后，DFFN进行门控卷积前馈和局部8×8频率滤波。

这里Q/V是StarIR内部投影，不是原窗口匹配的Q/K注意力；star组没有独立匹配描述子、窗口参考聚合或其闲置参数。
官方原始通道调制没有改成`1+CMU`。频率响应参数由所有图像共享，不能称为逐图动态生成的频率核。
空间、频率内部计算不是第三个编码器；没有专家、图像输出副分支或新增辅助损失。

参考实现与MIT许可固定在`third_party/starir_reference`，提交
`fc5f3681f16e600a5777dcc284e2b7040fdb0caa`。
完整窗口、FP32、非单位频率响应下，新核心与官方StarBlock比较输出及全部参数梯度。
适配只增加FFT的FP32保护和非8倍数特征的右/下反射padding（尺寸过小则复制），再裁回原尺寸。
频率滤波本身不会自动区分纹理、雨丝和噪声，也不能据此认定背景结构一定改善。
非重叠FFT窗口仍需检查边界伪影；正确padding并不保证没有伪影。

本版接入编码器B全分辨率阶段，与之前准备的`fre3.frequency_refine`替换及单Decoder DFFN实验不同。
它不是完整StarIR网络，也不是把官方预训练StarIR权重迁入；Star核心从头学习，载体来自已训练cross。

## 四组与公平性

| arm | B全分辨率阶段 | 相对cross新增活跃参数 |
| --- | --- | ---: |
| star | 共享浅层输入/输出接口，StarModule＋DFFN核心 | 17511 |
| match | 现有独立描述子＋窗口参考匹配核心 | 14233 |
| conv | 与star相同浅层输入/输出头，参数接近的普通卷积核心 | 17517 |
| control | 原cross结构，同预算继续训练 | 0 |

star和conv仅相差6参数；共享输入/输出头在相同种子下初始化一致，参数均实际参与恢复。
match是不同机制的功能对照，参数比star少3278，star-match差值不能完全归功于频域机制。
参数接近不代表速度、显存或FLOPs接近。control不是官方原AdaIR，而是训练后的同一cross载体。

默认四组均从cross组验证最优权重开始，目前为第18轮；用`--init-choice last`可统一改成最后轮，
或`--init-ckpt /绝对路径/cross.ckpt`显式指定。初始化、原权重SHA、数据和源码均记录在配置中。
每组创建新的Adam，是新的适配阶段；不是承接旧Adam的第19轮。新阶段恢复则原生加载完整新检查点。

每组40轮、每轮3072采样/1536微批/384次更新，batch2/累积4、patch192、BF16、seed20261013。
原Encoder/Latent/Decoder全部解冻，学习率2e-6；原频率模块及已训练上下文/融合模块5e-6；
只有新增B全分辨率阶段、B细节下采样投影和H融合5e-5。
学习率全程恒定，最终重建L1，无额外频率、结构或分类损失。
原频率掩码、频率交互、GDFN、共享Decoder结构不变，不混入软频带修正。
训练激活检查点对原Transformer和新B全分辨率阶段统一使用，减少显存，不改变有效batch。

每轮同一570条件固定验证，仍使用192中心裁块，并非完整独立测试集。
以相对官方固定参照的五任务平均PSNR增益选优，三档去噪先平均，无单任务门槛。
每组只保存last和一个均衡最优，每5轮打印窗口趋势，不自动停训或降学习率。
必须比较star与conv/control，不能把额外继续训练带来的收益归因于Star机制。

## 机制证据

每5轮在每个雨噪条件固定抽取8个验证样本。star诊断：

- bypass：关闭新增B全分辨率信息对细尺度融合及粗尺度注入的贡献。
- no_core：保留浅层输入/输出头，跳过整个StarCore。
- identity_star_filter：只将StarModule的学习频率响应设为1，保留FFT往返、归一化及空间/通道交互。
- identity_ffn_filter：只将DFFN的学习频率响应设为1，其余前馈和交互保留。
- no_channel_modulation：跳过通道乘法，检验它是否有用或造成过强衰减。
- no_fine_fusion / no_coarse_injection：分别关闭全分辨率融合或B新增特征进入下采样路径。

match保留现有self/uniform/shuffle参考选择诊断；conv使用no_core及两条融合链路诊断。
各干预语义不同，不直接把不同组的干预差值当作独立训练消融结果。
`delta_psnr=intervention-native`，正值表示干预更好；所有干预只作诊断，不影响选优。

同时记录空间/频率响应RMS、通道乘子及乘法前后RMS、有效融合修正、两个FFT响应及空间门控/通道调制梯度。
有非零梯度或输出变化只能证明路径可训练，不能证明有恢复收益。
重点观察雨噪残留和背景纹理损伤是否同时下降，以及去雾、低光照等已有优势是否保留。
测试图24/74仅作最终事后解释，不用于训练、验证选优或调参。

## 离线运行

```bash
# 按star、match、conv、control顺序训练
bash scripts/run_highres_star.sh

# 仅StarIR替换组；已有对照必须核对初始化、预算、学习率和选优一致
bash scripts/run_highres_star.sh --arms star

# 不执行训练、推理或写入
bash scripts/run_highres_star.sh --dry-run

# 短合成GPU前后向、显存及两次可丢弃Adam更新，不保存训练权重
bash scripts/run_highres_star.sh --preflight-only

# 四组验证最优权重完整测试，保存PNG，默认完整GoPro
bash scripts/evaluate_highres_star.sh
```

可加`--phase all`串行训练及测试，或`--phase report`只汇总。
所有入口拒绝与正在运行的项目训练/测试争用GPU，不停止其它任务。
相同命令按较新的完整last/best原生恢复优化器、调度器、采样epoch及训练循环。
更改初始化、轮数、学习率或源码请使用新tag。

输出：`experiment_results/highres_star/highres-star-v1/`。
权重：`experiment_checkpoints/highres-star-v1-{arm}-40-seed20261013/`。
验证与测试对照表为`validation_comparison.csv`和`test_comparison.csv`，每组保留区域误差和`fusion-audit-*.json`。
