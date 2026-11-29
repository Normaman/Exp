# Latent → RFEM → AFEM → 原Fre1：前接增强实验

## 本次确认的结构

```text
退化输入
   ↓
原编码器（E2后两块已有Star）
   ↓
原Latent：8个MDTA＋GDFN，H/8，384通道
   ↓
新增RFEM（仅rfem_afem组）
   ↓
新增AFEM（两组都有）
   ↓
原Fre1（RGB软分频、两路引导、FreRefine、末端CA和缩放全部保留）
   ↓
原Decoder L3 → 原Fre2 → 原Decoder L2 → 原Fre3
   ↓
原Decoder L1（第3块为已有TKSA） → 原Refinement → 输出卷积＋原图残差
```

这是**前接增强**，不是替换Fre1，不是替换Latent，不是此前的fre3核替换，也没有叠加此前的结构引导解码器。原三个Fre及它们的原退化RGB输入全部保留；原模型仍然使用软频带，不能宣称取消了全网络的高低频划分。

借鉴 `2026-TIP-AFE.pdf`（AdaptIR）图4中瓶颈的“RFEM→AFEM”顺序。原文瓶颈H/4、4C，本实验保留AdaIR的H/8、8C拓扑，不改成论文的最大池化主干。官方代码尚未发布，本实现是有明确差异的工程迁移，不是官方复现。

## 两个新增实验，不续跑原版

| arm | 结构 | 回答的问题 |
| --- | --- | --- |
| `rfem_afem` | Latent→RFEM→AFEM→原Fre1 | 上下文增强＋位置自适应恢复是否互补 |
| `afem` | Latent→AFEM→原Fre1 | 单独动态核频率调制的效果 |

默认先跑完整增强组，再跑AFEM-only消融。都从同一个已有最优起点加载：

`experiment_checkpoints/star-transfer-selected-v1-l2_joint-40-seed20261013/best-balanced-024-0.2319.ckpt`

两组的原有网络参数、AFEM初值、采样顺序、训练预算、学习率和损失相同。RFEM组额外拥有RFEM参数，因此是模块消融，不是严格等容量对照；若要归因到小波/感受野机制，后续还需相近容量的普通空间算子对照。已有原结构续训结果只在协议与预算一致时用于严格比较。

## RFEM的实现与适配

Haar分解产生LL/LH/HL/HH四个子带，每级用独立7×7逐通道卷积处理；继续对原始LL分解，重建时将更深层输出加入上一层LL，再逆变换。保留原分辨率的7×7逐通道分支，与重建结果相加。这些分支属于同一RFEM内部，不是新增独立图像编码器。

192裁块到AdaIR瓶颈是24×24。第一版使用**两级**，即24→12→6，不照搬论文三层。7×7卷积在6×6粗尺度会受padding影响，这是适配时需要观察的边界风险，不是已经确定的最优层数。奇数尺寸在Haar分解前仅向右/下replicate补齐，逆变换后裁回原尺寸；逐通道卷积使用零填充保持尺寸。

## AFEM的实现

- 当前特征经逐像素LayerNorm，分别用1×1卷积预测每位置7×7有符号核修正和两个频率组增益。
- 核在同一位置跨通道共享，不生成C×C动态核。
- **FFT作用在7×7核上，不是特征图或输入RGB。** 两个固定互补径向组包括全部核频谱系数。
- 增益使用`2*sigmoid(logits)`，范围(0,2)，不是退化置信度；这是工程选择，不是声称原论文使用该激活。
- 调制后逆变换，得到每个位置的有效恢复核，对当前特征执行邻域聚合；不取绝对值。
- 复用独立旧包中的分行展开/反向重算原语，默认每16行处理，避免完整BC49HW展开常驻。核生成与累加FP32，外围沿用混合精度。

## 恒等初始化：不再功能拟合

新RFEM的原分辨率卷积初始化为单位映射；各级小波卷积初始化为零。因此初始RFEM(x)=x，且每级卷积仍可立即接收梯度，没有再乘一个零初始化gamma或零输出投影。

新AFEM的核修正和组增益logits均初始化为零。有效核可写为：

`K_final = I + delta_K`，输出为`x + apply(delta_K, x)`。

频域直接计算：

`FFT(delta_K) = FFT(kernel_residual) + FFT(I + kernel_residual) * group_gain_delta`。

其中`group_gain_delta = 2*sigmoid(logits)-1`。这个写法与完整核调制后减单位核在代数上相同，但初始修正频谱严格为零，避免“单位核FFT再IFFT再相减”的浮点误差。不是新增永久并行编码器，也没有把模块输出整体乘零来阻断学习。

因此不需要teacher-I/O拟合、长时间追回或使用GT优化初始化。首次离线运行只在每任务4张固定训练侧留出裁块上做FP32完整模型一致性审计：输出最大误差≤1e-5，任一任务平均PSNR变化不低于−1e-4。失败则报错，不启动训练，不自动转入拟合或放宽阈值。

正式训练开始前仍保存370裁块与208整图初始验证，检查完整协议下与起点的一致性。标准测试图24/74不用于初始化检查、训练损失、系数选择或选checkpoint。

## 离线运行

```bash
# 查看计划，不创建实验目录、不做推理、不训练
bash scripts/run_bottleneck_afem.sh --dry-run

# 默认：一致性检查 → RFEM+AFEM 40轮 → AFEM-only 40轮
bash scripts/run_bottleneck_afem.sh

# 如先只跑完整增强组
bash scripts/run_bottleneck_afem.sh --arms rfem_afem

# 单独做初始化审计；不做拟合或训练
bash scripts/run_bottleneck_afem.sh --phase prepare

# 读取已有整图验证和每5轮趋势；不训练
bash scripts/run_bottleneck_afem.sh --phase report
```

旧 `run_adaptive_kernel.sh` 是fre3替换实验，保留不改；**本版使用新的 `run_bottleneck_afem.sh`**。改变tag、epoch上限或LR时必须正确建立新配置；不允许静默改变已经开始的原生实验。重复同一训练命令会从最近完整轮last续训并恢复AdamW，而不是重新加载起点。

## 固定训练配置

- 每组40新轮；3072次采样/轮，batch2、梯度累积4，即1536微批、384更新。
- patch192，BF16混合精度，workers2；五任务各20%采样概率，有放回采样不保证逐轮精确配额或全图覆盖；去噪仅sigma25。
- 所有有效主干解冻。仅冻结原模型中未使用的Fre兼容参数，不能将其误读为冻结主干。
- 恒定分组LR：原主干2e-6，原频率共享参数5e-6，新增RFEM/AFEM及已有adapter 5e-5；AdamW，weight_decay0.01。
- 最终RGB L1，五任务同一公式，无梯度/FFL/分类/专家/中间读出损失。
- 每轮370张固定训练侧裁块验证；开始、每5轮和最后轮做208张固定FP32训练侧整图验证。208张为噪100、雨20、雾32、模糊8、低光照48，不是标准测试集，也不代表整个验证集。
- 只保存一个整图五任务等权平均PSNR最优和last，不保存单退化最优。
- 每5轮输出两组各5轮均值趋势，不自动停训、降LR；非有限loss/梯度报错保护。

## 是否真的利用新增模块

每5轮在少量训练侧雨噪验证图进行：

- `bypass_all`：同时绕过新增模块，保留**当轮**主干权重；不是恢复原起点checkpoint。
- `bypass_rfem`：只绕过RFEM（仅完整增强组）。
- `bypass_afem`：只绕过AFEM。
- `flat_groups`：组增益改成均值，保留局部整体强度、移除组间频率选择。
- `shuffle_gains`：仅平移增益图，破坏增益与当前位置对应关系，不同时打乱核和特征。
- 记录最终PSNR变化、输出RMS变化、RFEM更新RMS、AFEM增益空间差异和组间差异。

这些是敏感性证据，不是定位唯一“删网格层”。继续记录纹理区、平坦区、近干净结构区和雨影响区误差。若背景保留改善但雨纹残留增加，不能直接判成功。前接模块可能被后续Fre利用，也可能被削弱，必须看这些实际干预与五任务结果。

## 测试脚本

```bash
# 两组各测最优与最后轮；保存图片，完整GoPro611张
bash scripts/evaluate_bottleneck_afem.sh

# 完整增强组最优／最后轮分别测试
bash scripts/evaluate_bottleneck_afem.sh --arms rfem_afem --which best
bash scripts/evaluate_bottleneck_afem.sh --arms rfem_afem --which last
```

顺序：低光照→去噪→去雨→去雾→去模糊；统一FP32 RGB、seed0、sigma25；仅GoPro使用256分块、重叠32，保持已有协议。图片与指标在 `experiment_results/bottleneck_afem/bottleneck-afem-v1/evaluations/` 的variant/result目录下，包含 `summary_metrics.csv`、`per_image_metrics.csv`、`restored_images/`。支持中断后重复同一命令继续，每完成一个任务更新指标。

权重位于 `experiment_checkpoints/bottleneck-afem-v1-{rfem_afem|afem}-40-seed20261013/`，日志位于同名 `experiment_logs/`。本版不删除或改写旧模型、旧结果与旧签名。

## 本次工程验证，不是效果实验

- 新增13项测试及79项已有回归共92项通过。覆盖奇偶尺寸Haar往返、RFEM/AFEM恒等初始化、完整模型输出与旧权重一致、梯度、干预、注册、原生重载、初始化审计不使用优化器、五轮报告及断点续训。
- 两个训练入口的dry-run与shell语法检查通过，未创建本版真实实验目录。
- 加载实际第25轮起点，在随机192输入上进行FP32完整前向比较，新增RFEM+AFEM后的最大输出差值为0。
- RTX4060 Laptop上随机 `2×3×192×192` BF16前向与反向通过，所有计算梯度有限；RFEM原分辨率、两个小波级以及AFEM核/增益生成器在首次反向均有非零梯度。无优化器更新。
- `rfem_afem`：总参数29,018,329，有效可训练28,975,231，新增193,203。
- `afem`：总参数28,845,529，有效可训练28,802,431，新增20,403。
- 合成检查峰值PyTorch allocated约1222.5MiB，不包含AdamW、全部CUDA开销或整图验证，不能当作正式训练显存上限/一轮耗时。
- 未在真实数据上训练、拟合或测试标准测试集，没有指标提升结论。
