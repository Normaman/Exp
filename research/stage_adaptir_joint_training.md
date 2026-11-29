# 阶段重构模型：从拟合最优状态直接进行GT联合训练

## 本次改变的只有训练入口与优化协议

网络仍是 `experiments/stage_adaptir` 已实现的三Fre交互＋15处解码MDTA替换，参数28,197,577；软频带、Star编码器、原单块TKSA、GDFN和跳连保留。新入口位于独立包 `experiments/stage_adaptir_joint`，不会修改旧实验源代码或指纹。

**这不是从零训练，也没有切换到完整数据集。** 仍使用当前压缩数据集、五任务联合训练，全部有效参数解冻。原拟合失败的报告保持`passed=false`；这是用户明确接受现有损伤后开展的独立监督适配实验，不是将旧门槛偷偷放宽或改成通过。

## 选择的是1536步最优，而不是2048步最后

初始化读取：

`experiment_results/stage_adaptir/stage-adaptir-v1/migration/fit-last.pt`

该文件同时保存`state_dict`（2048步最后状态）和`best_state`（1536步共同最优状态）。本入口只选择`best_state`，核对原配置、迁移指纹、最终报告以及对应`fit-1536.json`记录，完整记录源文件SHA256。

初始参考裁块相对原起点仍有明显损失：去噪25 −1.3165dB、去雨−6.2463dB、去雾−6.1047dB、去模糊−1.4644dB、低光照−6.3446dB。这些是原审批的20个训练侧留出裁块，不是标准测试集，也不是370裁块或208整图验证结果。

- 不再执行任何教师拟合，不导入拟合优化器，不加载2048步最后状态。
- 正式模型初始化时逐张量核对选中状态；只允许spectral/dynamic标记改变。
- 新建AdamW、正式训练步数从0开始。`fit-last.pt`绝不能当作Lightning的`--resume`断点。
- 继续已有**正式**训练时，恢复原生last、AdamW动量、预热调度和成功更新计数，不重新初始化或拟合。

## 更积极、但有预热的联合适配

| 参数组 | 峰值LR | 相对旧迁移后微调 |
| --- | ---: | --- |
| 原主干，含已有Star与TKSA适配参数 | 2e-5 | 原主干从2e-6提高10倍；已有adapter不再误当新模块 |
| 原频带引导、软频带截止、输出para1/para2 | 2e-5 | 旧共享频率参数从5e-6提高4倍 |
| 替换算子、动态核与增益、条件传递、阶段RFEM | 1e-4 | 从5e-5提高2倍 |

第1轮的384次优化更新，从各自峰值的10%线性预热到峰值；此后保持恒定，不自动降低学习率或按性能早停。预热按**优化器更新**而非微批次计数，并原生恢复调度状态。这是一套用于新结构联合适配的起始方案，不是已验证的最优学习率，较大的更新也有性能波动风险。

正式损失只有五任务统一的最终RGB L1，无教师图像/特征拟合损失、FFL、梯度、任务分类或专家损失。AdamW weight_decay0.01；梯度范数裁剪1，非有限损失/梯度报错保护。

## 预算、采样、验证不变

- 默认仅`spectral`一组40轮，不排队原版或dynamic对照；每轮3072次抽样，batch2、累积4，即1536微批、384次更新。
- 192裁块、BF16、workers2；五任务各20%抽样概率，去噪只训sigma25；有放回采样不保证逐轮覆盖全部图像。
- 每轮370个固定训练侧裁块验证；开始、每5轮与最后轮，208张固定FP32训练侧整图验证。不是标准测试集。
- 一个五任务等权整图最优＋last，每完整轮保存last，不保存单任务最优。
- 每5轮输出窗口趋势，不自动停训/降LR；前5轮仅是检查窗口，不是总训练预算。
- 裁块增益相对本次1536步初始化，主要反映追回损伤。整图同时提供`delta_vs_source`（原Star第25轮起点）和官方参考，不能把追回5dB叫成超过原权重5dB。
- 每5轮仍检查频率增益平坦化、条件置零/错位、单位核，并记录雨噪区域误差。

## 一条离线训练指令

```bash
# 只检查原拟合元数据、拟合最优选择和将执行的命令；不写文件、不推理、不训练
bash scripts/run_stage_adaptir_joint.sh --dry-run

# 直接GT监督训练改进组；不再拟合，也不训练对照组
bash scripts/run_stage_adaptir_joint.sh

# 中断后再次执行同一命令：自动恢复最近完整轮的原生last
bash scripts/run_stage_adaptir_joint.sh

# 只读取已有整图指标与五轮报告
bash scripts/run_stage_adaptir_joint.sh --phase report
```

需要变更LR、轮数、预热或数据时使用新tag，不允许静默改变已有正式实验。旧的`run_stage_adaptir.sh`仍保留旧门槛，不用于本次监督训练。

GPU上有项目训练/测试时拒绝启动，不会自动终止任何进程。启动前会完整做初始验证，因此先显示Sanity Checking属于正常流程，不是又开始拟合。

## 测试最优与最后

```bash
# 默认只测spectral，best＋last，保存PNG，完整GoPro611张
bash scripts/evaluate_stage_adaptir_joint.sh

bash scripts/evaluate_stage_adaptir_joint.sh --which best
bash scripts/evaluate_stage_adaptir_joint.sh --which last
```

测试顺序：LOL→BSD68 sigma25→Rain100L→SOTS→GoPro；FP32 RGB，seed0；GoPro为256 tile/32 overlap，图片数不受限。支持按已完成图片恢复测评。

新结果：`experiment_results/stage_adaptir_joint/stage-adaptir-joint-v1/`。

新正式权重：`experiment_checkpoints/stage-adaptir-joint-v1-spectral-40-seed20261013/`。

保留原拟合文件、原配置/报告/1536步记录以及原参考权重，后续检查需要这些溯源文件；不要在正式实验期间清理或改写它们。

## 实现核验

单元测试覆盖：真实选择best而非last、保留失败审批状态、检查元数据一致性、旧adapter低LR/替换算子高LR、线性预热后恒定、AdamW与预热跨断点精确恢复、未完成轮拒绝恢复、完整测试指令。CPU微型合成循环不构成真实数据训练。

已在现有真实拟合文件上执行dry-run，识别1536步最优与2048步最后；没有因此创建正式实验目录、修改原报告、执行拟合或启动正式训练。

RTX4060 Laptop另做一次随机`2×3×192×192` BF16完整前向/反向检查：没有读取训练图、没有优化器更新，所有已计算梯度有限。单次冷检查约3.37秒，PyTorch峰值allocated1555MiB、reserved1864MiB；不含AdamW状态、验证参考网络、数据加载或整图验证，不能据此推算正式epoch耗时或保证所有验证图片都在同一显存峰值内。
