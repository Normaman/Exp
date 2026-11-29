# 完整StarIR上的局部全频修正：独立研究原型

## 边界与来源

- 主干直接使用 `third_party/starir_reference/official_all_in_one_model.py`，来源及许可
  在同目录provenance.json/LICENSE中。默认48通道、[3,3,7]、4个refinement块，
  纯主干8,815,536参数。不是AdaIR中只替换两个块的旧Star实验。
- 三尺度新版8,824,125参数。参数增量8,589不等于显存/耗时增量；新增RGB频谱状态
  及训练辅助监督仍产生计算开销。
- 既有AdaIR/Star迁移实验、权重、配置和模型工厂文件均不修改。
- 新模块是研究候选，尚无恢复效果结果或创新充分性结论；窗口频率处理不是新概念。
- 默认从零开始，不自动下载或加载AdaIR/旧Star混合权重。可以显式提供纯官方StarIR
  --init-starir，此时所有组从同一个严格校验的权重开始，并使用单独tag。

## 实际结构

输入 → 官方Star编码E1 → 下采样 → E2 → 下采样 → E3
→ 官方D3 → 新模块(H/4)
→ 上采样/官方Fuse(skip E2) → 官方D2 → 新模块(H/2)
→ 上采样/官方Fuse(skip E1) → 官方D1 → 新模块(H)
→ 官方refinement → 官方残差输出头 → 输出。

StarIR本来没有FreModule。因此本版是仿照Fre的模块级接口，在三个解码阶段增加
独立参数的核心恢复单元，不宣称替换了StarIR中的“旧Fre”，也未替换其StarBlock。

每个新单元从特征读出一个RGB状态（对齐观测+可训练3通道残差），分析完整8×8 DCT；
步长4、重叠归一化重建。窗口上下文、观测频谱和当前RGB频谱产生带符号修正。
控制器额外看修正本身，输出窗口×频率位置的共享RGB执行比例，范围[0,1]。
RGB修正通过1×1投影反馈到主恢复特征，实际影响后续恢复，非仅辅助损失。
不预设高频=噪声/雨丝，不按任务选择路由/损失，不额外设置高低频截止。

独立RGB读出使训练目标有图像意义；没有把任意特征通道当作干净图像子带。
原始StarBlock已有的FFT没有取消；本研究不是证明DCT比FFT更优。
三个新模块的修正提案输出初始化为零，共同主干初始化相同时，首个前向严格等价于基线。
控制器不设可学习残差gamma；仍需检查提案是否学成零、是否真正影响最终输出。

## 四种模式

| arm | 实际处理 | 监督 |
|---|---|---|
| baseline | 完整原版StarIR | 最终L1 |
| proposal | 三尺度完整频谱提案全部执行 | 最终L1+RGB状态/提案/接受结果L1 |
| gated | 同上，加普通自适应控制 | 同上，无控制系数真值 |
| contribution | 与gated完全同结构 | 额外监督局部修正最优步长 |

训练时的步长目标是RGB频谱系数的平方误差最优解：
`a*=clip(sum_RGB(delta*(GT-current))/sum_RGB(delta²),0,1)`。
目标停止梯度；极小提案能量不参与步长监督。所有任务使用同一规则。
独立提案/状态L1防止控制器通过永远不更新规避恢复。

限制：该目标只在对应系数/候选方向上最优。重叠重建、特征反馈和后续网络都会改变
最终效果，因此不保证最终RGB误差单调下降。普通门控对照不可省略。
baseline vs contribution包含容量与中间监督变化，不能单独证明贡献监督有效；
核心机制证据来自gated vs contribution，再加固定/打乱/旁路干预。
后续需要“仅中间监督/相近容量空间算子”等对照，当前原型不宣称消融已经完整。

## 默认小数据试验设置

- 当前data_reduced，按原有场景组留出10%，不使用测试集训练/选权重。
- 去噪只σ25；五任务各20%概率、有放回采样，不保证单轮每图都被抽中。
- 40轮是筛选预算，不是完整StarIR复现或充分收敛结论；3072样本/轮，batch2、累积4，
  1536微批/384更新每轮；patch192，BF16，workers2，全部主干解冻。
- 从零默认AdamW 2e-4，384更新线性预热后恒定，不自动降LR/早停。这个LR是实验起点，
  不是已验证最优值。若加载纯预训练权重，应新tag显式设适合续训的较小LR。
- image_aux_weight=.05，gain_weight=.01也是待验证初值；warmup同时渐入辅助项。
- 每轮370条件固定中心裁块FP32；每5轮训练侧208张整图FP32均值选best，GoPro验证8张
  采用256/32分块。末轮也做整图验证。只保存一个best及滚动last。
- 每5轮打印相邻两组5轮中心裁块均值，不自动停止/降学习率。
- 断点恢复保存AdamW、预热调度、Lightning循环、随机状态，采样器按epoch重建。
  同tag要求完全相同配方；延长上限需要显式新续训方案，不在此处静默改写。

## 离线指令

```bash
# 仅打印命令和预算，不写配置、不读取模型权重、不训练。
bash scripts/run_starir_local_frequency.sh --dry-run

# 只保存配置
bash scripts/run_starir_local_frequency.sh --phase prepare

# 主比较：纯StarIR → 贡献监督模块，顺序运行；中断后同命令恢复
bash scripts/run_starir_local_frequency.sh

# 全四组消融，同tag的公共配方不变
bash scripts/run_starir_local_frequency.sh --arms baseline proposal gated contribution

# 可先只跑纯主干，确认从零训练与统一恢复的基础表现
bash scripts/run_starir_local_frequency.sh --arms baseline

# 同一组的验证最优与最后权重，完整五任务+全部611张GoPro，保存PNG与逐图指标
bash scripts/evaluate_starir_local_frequency.sh
# 或只测一组
bash scripts/evaluate_starir_local_frequency.sh --arms contribution --which best last

# 汇报已写出的整图验证
bash scripts/run_starir_local_frequency.sh --phase report

# 后续机制检查（独立结果名；示例仅测完整Rain100L，GT不参与推理）
python -m experiments.starir_local_frequency.evaluate \
  --ckpt /absolute/path/to/contribution/best-checkpoint.ckpt \
  --tasks derain --denoise-sigmas 25 --save-images --resume-evaluation \
  --intervention bypass --result-name contribution-bypass-rain100
# 另用native/uniform/shuffle重复，必须分别使用不同result-name。
```

新结果：`experiment_results/starir_local_frequency/starir-lf-v1/{arm}/`。
新权重：`experiment_checkpoints/starir-lf-v1-{arm}-seed20261013/`。
评测顺序LOL/噪声/雨/雾/模糊；σ25；标准测试FP32，GoPro256/32；每张与每退化更新CSV。
测试从已有标准evaluate_experiment复用，仅进程内注册新模型，不修改旧公共代码。
所有模型对非32倍数图像右/下replicate padding后裁回，因此不能声称与其他模型
边界处理完全相同；基线与改进版严格使用相同padding。
--max-images只提供首N张冒烟检查，不可作为随机抽样论文结果。

真实GPU速度/显存尚未测量；CPU单元测试不代表训练性能。没有在对话内启动正式训练。
