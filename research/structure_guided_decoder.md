# 结构匹配—恢复载荷解耦：可运行改版

实现位于 `experiments/structure_guided_decoder/`，没有修改旧实验包、旧权重或签名。不会再次训练原版或当前最佳结构的继续训练对照。

## 直接运行

```bash
bash scripts/run_structure_guided_decoder.sh
```

默认只运行 `joint` 联合改版。流程为：固定起点加载 → 初始化审计 → 必要时有上限的功能拟合 → 初始化门槛检查 → 新结构正式训练。脚本由用户离线执行；本次开发没有启动此流程。

重复执行相同指令会自动从本组 `last.ckpt`（缺失时检查本组best）恢复完整优化器及训练状态，不会重新开始原版训练。只接受完整保存的epoch。源码、数据或训练设置变化时要求新tag，避免误接旧实验。

只查看计划，不生成实验文件、推理或训练：

```bash
bash scripts/run_structure_guided_decoder.sh --dry-run
```

需要三个改版消融连续离线执行时：

```bash
bash scripts/run_structure_guided_decoder.sh --tag structure-guided-decoder-ablation-v1 --arms frequency decoder joint
```

没有baseline/control训练分支。已有原版结果可以引用，但只有数据、起点、预算及监督一致时，才能当作严格的同预算机制对照。下面的辅助监督若未在旧对照中出现，不能把联合收益全部归因于结构。

## 结构改动

共同基础：已有Star25权重，三尺度软频带、L2后两块Star、D1第3块TKSA。起点默认：

`experiment_checkpoints/star-transfer-selected-v1-l2_joint-40-seed20261013/best-balanced-024-0.2319.ckpt`

| 组 | 频带交互 | 后续解码关系 |
| --- | --- | --- |
| frequency | 三个Fre替换 | 原解码器保留 |
| decoder | 原Fre保留；从进入Fre的当前特征读出结构状态，与joint的状态来源一致 | D3/D2/D1全部替换关系接口 |
| joint（默认） | 三个Fre替换 | D3/D2/D1全部替换关系接口 |

联合版保留软频带FFT分析、原频带引导交叉注意力、编码器、Star、Latent、跳连、上/下采样、所有GDFN、Refinement和最终RGB残差。三个Fre中的 `FreRefine` 和 `channel_cross_agg` 被移除，不是继续叠加旧恢复分支。

新Fre：频带引导交叉注意力产生高低频载荷，拼接投影生成V；当前恢复特征与上一阶段结构状态更新匹配表征R，由R生成Q/K，按通道关系聚合V，仍使用源Fre的para1/para2恢复接口。不存在任务分类或专家。

解码器D3六块、D2六块、D1四块共16块更新R并用其生成Q/K；V仍来自当前归一化恢复特征。复制原MDTA/TKSA的QKV、深度卷积、温度和输出投影；D1第3块继续采用原有四稀疏比例的TKSA混合，不把其他15块也换成TKSA。原LayerNorm、GDFN和残差保留。

结构状态沿同一恢复路径传递、对齐尺度，不另建第三套编码器。每个更新器以当前归一化特征为基础，加上零初始化的创新项；因此解码器迁移时保持原始关系计算起点，创新项本身仍立即可接收梯度。R不是天然干净表征，可靠性必须验证。

注意力是每头 `d×d` 的**通道注意力**，不是 `HW×HW` 的全局空间检索。

## 初始化与功能拟合

- 原起点只作为冻结教师，不更新、不覆盖，也不在推理模型中保留。
- 先用训练侧固定留出验证图，每任务4张192裁块，审计新结构未经更新时的PSNR差值。
- Fre的真实替换不声称零损伤。若任一任务平均下降超过0.15dB，只优化新Fre聚合器，使用训练图上原Fre的输入/输出进行功能拟合；不以GT为拟合目标。
- 默认最多1024次拟合更新，每128次检查一次。按最差任务的平均差值选择拟合状态，达到门槛即可结束；失败会保存报告并拒绝进入正式训练，**不会无限拟合或自动放宽门槛**。
- 迁移通过只是保护初始化，不证明方法优于原版；小规模初始化检查也不能替代完整验证。

拟合上限可用新tag调整，例如 `--tag structure-guided-decoder-fit2048 --prepare-max-steps 2048`。不建议在失败原因未明确时直接增加上限。

## 正式训练设置

| 项目 | 默认值 |
| --- | --- |
| 新训练轮数 | 40 |
| 每轮 | 3072次采样，1536个microbatch，384次优化器更新 |
| batch / 累积 / 有效batch | 2 / 4 / 8 |
| patch | 192×192 |
| 任务 | 去噪σ25、去雨、去雾、去模糊、低光照，各20%抽样概率 |
| 精度 | BF16 mixed |
| 解冻 | 所有实际参与恢复的骨干及新模块；不只解冻Decoder |
| 恒定LR | 原骨干2e-6，原频率共享参数5e-6，新结构/沿用adapter参数5e-5 |
| 优化器 | AdamW，weight decay .01；拟合后使用新优化器；正式续训恢复原生状态 |
| 自动停止/降LR | 无；非有限loss/梯度会报错保护权重 |
| 权重保存 | rolling last + 一个五任务均衡best；不保存单退化best |

抽样是有放回概率采样，每轮不保证五任务数量严格相等或所有图片都出现。沿用已有按scene分组的训练/验证划分和可寻址增强种子，不使用测试集训练。

损失：最终RGB L1 + `0.01 × ramp × L_matching`。ramp在前384次正式更新内从接近0增长到1。`L_matching` 用四个状态读出头，预测GT按尺度对齐后的有符号局部对比度梯度（频带单改版为三个头），所有五任务同一公式和系数；推理不使用GT、标签或读出头输出。此损失是表征监督，不是最终RGB高频加权，也不保证R一定可靠。

0.01是初版可调系数，不是经过最优搜索或参数梯度校准的结论。为了区分结构与新增监督，需有零辅助权重的改版对照；原版不用重跑：

```bash
bash scripts/run_structure_guided_decoder.sh --tag structure-guided-decoder-l1-v1 --structure-weight 0
```

## 验证与诊断

- 每轮：沿用固定训练侧192中心裁块验证，当前数据为370个条件；记录五任务PSNR、SSIM及雨/噪区域误差。裁块趋势差值相对本组迁移后的起点，不冒充官方或测试差值。
- 起点、每5轮及最后一轮：沿用固定208张训练侧整图验证，FP32；去模糊tile256/overlap32。best按五任务等权平均PSNR选择，不设额外去雾准入条件。
- 每5轮：打印最近两组各5轮的均值变化，不自动停训或调LR。
- 每5轮：在少量训练侧验证图做 `structure_off`、`no_history`、`shuffle_history` 干预。分别去掉学习创新、移除历史、错位历史与当前特征的对应，记录PSNR变化与输出RMS。
- `shuffle_history` 是历史对应关系干预，不是将Q/K同时置换后声称空间检索变差；通道相关性可能对同步空间置换不敏感。
- 结构监督下降但上述干预几乎无影响时，不能声称结构表征对恢复产生实际贡献。保护结构也不能以增加雨噪残留为代价。

来源/官方参考仅用于固定推理比较，不进行续训。新study首次整图验证会建立参考指标缓存，之后复用；这会增加首轮等待时间，不是卡死。

## 测试最优与最后

```bash
bash scripts/evaluate_structure_guided_decoder.sh
```

默认依次测最优和最后，保存PNG并逐退化更新指标；顺序低光照→去噪σ25→去雨→去雾→去模糊，SOTS完整500、GoPro完整611，不设100张上限。best和last即使同一轮也分开命名。中断后同指令可校验并接着评测。

只测最优：

```bash
bash scripts/evaluate_structure_guided_decoder.sh --which best
```

自定义tag训练后，评测传同一tag即可，不必重复epochs/LR参数：

```bash
bash scripts/evaluate_structure_guided_decoder.sh --tag structure-guided-decoder-l1-v1
```

实验配置和报告：`experiment_results/structure_guided_decoder/<tag>/<arm>/`。权重：`experiment_checkpoints/<tag>-<arm>-<epochs>-seed20261013/`。

## 本次开发验证

单元/CPU微型Lightning集成测试覆盖三个改版、初始算子等价、复制权重不变、原生重载、梯度、无标签接口、有限结构目标、优化器分组，以及best/last保存与原生断点恢复。

真实网络、随机输入 `batch2×192×192` 在本机RTX4060 Laptop上做了一次BF16前向与反向，无优化器更新：29,437,014参数，3个Fre替换，16个解码块替换，梯度有限；峰值PyTorch allocated约1495MiB。不含优化器状态、CUDA全部开销与整图验证，不是正式训练显存上限或单步速度估计。未运行真实数据拟合、正式训练或测试集评测；因此尚无性能提升结论。
