# 瓶颈 RFEM＋AFEM：独立高学习率续训

## 新增20轮入口（用户当前选择）

```bash
# 从原第16轮断点开始，新增20轮，到累计第36轮；不运行plus10分支
bash scripts/resume_bottleneck_afem_high_lr_20.sh

# 只读检查
bash scripts/resume_bottleneck_afem_high_lr_20.sh --dry-run

# 中断后仍执行同一训练命令；只汇报已有指标
bash scripts/resume_bottleneck_afem_high_lr_20.sh --phase report

# 完整测试本组最优和最后，保存图片
bash scripts/evaluate_bottleneck_afem_high_lr_20.sh
```

本组标签 `bottleneck-afem-high-lr-20ep-v1`；权重目录
`experiment_checkpoints/bottleneck-afem-high-lr-20ep-v1-rfem_afem-plus20-seed20261013/`。
新增7680次优化器更新；累计第21、26、31、36轮整图验证及五轮汇报。
学习率、数据、模型、AdamW状态继承等与下文相同。该独立标签避免改写已准备的plus10配方。

只针对已经训练的 `bottleneck-afem-v1 / rfem_afem` 插入版，不是三尺度重构版，也不是 AFEM-only。
不运行原版续训对照，不启动教师拟合。旧代码、原第10轮最优和第16轮last都不改写。

## 默认离线指令

```bash
# 只读检查，不创建实验、不推理、不训练
bash scripts/resume_bottleneck_afem_high_lr.sh --dry-run

# 用户离线执行：从第16轮继续，额外10轮，到累计第26轮
bash scripts/resume_bottleneck_afem_high_lr.sh

# 中断后重复同一指令，自动选择本分支最新完整断点，恢复动量与计数
bash scripts/resume_bottleneck_afem_high_lr.sh

# 只汇报已有结果
bash scripts/resume_bottleneck_afem_high_lr.sh --phase report
```

默认学习率：

| 参数组 | 原值 | 新值 |
| --- | ---: | ---: |
| 大部分原主干 | 2e-6 | **5e-6** |
| 频率共享参数 | 5e-6 | **1e-5** |
| 新增模块及原有适配参数 | 5e-5 | **5e-5** |

保持旧参数分组和顺序。第三组沿用旧定义，除瓶颈新增模块外，也包含已训练的Star/TKSA/截止参数等适配参数，并非全是新参数。

## 不是重新初始化优化器

旧断点保存的LR会覆盖新构造优化器的LR。因此新入口建立单独的 `transition.ckpt`：

- 模型状态、AdamW动量/二阶矩/内部step、Lightning训练循环和成功更新计数原样保留。
- 只改变三组的记录学习率、独立实验超参数，以及checkpoint保存路径的回调元数据。
- 清除旧回调路径，防止新分支保存最优时误删旧目录权重。
- 新分支单独选择自身最优；不将旧第10轮权重伪装成高LR阶段训练产物。
- 不改变原文件，不加载旧测试结果参与选择；不进行功能拟合。

这属于显式改变LR的续训，不是“原配方完全未变的精确恢复”。后续在本分支内恢复，才按新配方原生恢复全部状态。

## 不变的训练设置

- 当前压缩数据集，五任务等概率，去噪仅sigma25；没有自动切换完整数据集。
- 192裁块、batch2、累积4、BF16、workers2；每轮1536微批/384更新，新增10轮共3840更新。
- 有效主干参数全部解冻，统一最终RGB L1；模型结构不改。
- 学习率保持新值，不新加预热/衰减，也不自动早停；非有限损失/梯度仍立即报错。
- 采样器按原累计轮次继续，第一轮为 `source_epoch65 + current_epoch16 =81`，不会重复从原epoch0抽样。

## 验证与输出

- 每轮：同一370张固定192裁块，累计文件名 `validation-017.json` … `validation-026.json`。
- 字段 `deltas` 相对原Star25；`delta_vs_parent` 相对第16轮，不能把二者混淆。
- 开始前：对恢复后的第16轮网络执行一次208张FP32整图验证，作为高LR阶段零更新起点。
- 新增第5、10轮（累计第21、26轮）：同一208张整图验证、模块干预和五轮窗口报告。
- 只汇报，不自动降LR/停训。最佳权重只依据训练侧整图验证选取，标准测试集不用来决定训练。
- 每个完整轮保存last，只保留一个新阶段best；第一个新best在新增第5轮整图验证后才出现。

新结果目录：

`experiment_results/bottleneck_afem_continue/bottleneck-afem-high-lr-v1/rfem_afem/`

新权重目录：

`experiment_checkpoints/bottleneck-afem-high-lr-v1-rfem_afem-plus10-seed20261013/`

## 完整测试最优和最后，保存图片

```bash
bash scripts/evaluate_bottleneck_afem_high_lr.sh
bash scripts/evaluate_bottleneck_afem_high_lr.sh --which best
bash scripts/evaluate_bottleneck_afem_high_lr.sh --which last
```

低光照→去噪25→去雨→去雾→去模糊；全量、FP32、seed0、保存PNG、逐图可恢复，完整GoPro611张，仅GoPro使用256/32分块。
新分支使用自己的评估入口，不能拿旧 `evaluate_bottleneck_afem.sh` 直接读新配方权重。

## 安全与复现

旧配方、数据清单及source/official/parent/best文件的指纹仍被核查。更改本分支参数需新tag；旧参考文件不要清理或覆盖。
训练/测试前检查GPU有无其他项目进程，不会自动终止它们。
CPU合成数据测试验证LR实际恢复、动量step延续、轮次不回退、模型/优化器源文件不变及新增五轮汇报时机；不属于真实数据训练。
