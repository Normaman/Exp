# 三尺度结构条件化 AFLB 替换：实验原型

状态：实现和合成测试，不代表性能已验证，更不代表新颖性已确定。研究问题是：
相同频段包含结构和退化时，局部匹配与按窗口变化的频谱处理能否减少结构损伤，
同时保持去退化能力？没有把“高频=退化”作为判别规则。

## 1. 替换边界

继承 `net/model_original.py` 的原始 AdaIR U 型骨架（dim48，blocks[4,6,6,8]，
refinement4）。**不是历史 AFEM26、Star、软频带或 TKSA 模型的续训。**

- A：原始 AdaIR forward 与全部三个原始 FreModule，不修复、不暗改其频带掩码。
- B—F：`fre1/fre2/fre3` 整体替换为 `NewRestorationBlock(X,S)`；旧频带掩码、
  两个引导交叉注意力、FreRefine、末端交叉注意力全部退出模型和 state_dict。
- 编码器、Latent、解码器、GDFN、跳连、上下采样、RGB 输出残差保持原始设计。
- 所有有效主干权重解冻。无原始块更新提案、无输出端 detail head、无专家路由。

```text
RGB X → Embed → E1 → Down → E2 → Down → E3 → Down → Latent
                              原始编码器/主干不变          ↓
                                                新模块1，384通道
                                                        ↓ Up
E3 ────────────────────────── Concat + 1×1 → Decoder3 → 新模块2，192通道
                                                        ↓ Up
E2 ────────────────────────── Concat + 1×1 → Decoder2 → 新模块3，96通道
                                                        ↓ Up
E1 ────────────────────────── Concat → Decoder1 → Refinement → Output + X

每个新模块：
X + S → 条件编码 C ─┬→ 局部空间 Q/K 的条件增量 → 邻域聚合当前特征 V ─┐
                   └→ 每窗口频谱响应系数 → 复数 FFT 滤波 → IFFT ───┤
                                        Concat → DWConv/GELU/1×1 → bS+aΔS
```

条件是受退化影响的学习表征，不是已知干净结构、语义分割或校准过的置信度。
空间 Q/K 是邻域像素关系，不是通道注意力；不是将通道矩阵误当空间矩阵。
频域是8×8窗口的完整 rFFT2，不再划高低频；默认两组相差4像素的窗口平均，
降低对窗口网格的依赖，**不能保证完全无接缝**。
共享频谱响应加上条件生成的窗口响应，可衰减或增强；逆变换后不取 abs。
频谱增益为实数，保留输入的复数相位，**不声称直接预测或恢复缺失相位**；
空间路径与最终融合可以生成额外修正。4个频谱响应基不是恢复专家。

## 2. 六组可独立运行的消融

| 表格 | CLI arm | 空间条件 | 频谱条件 | 损失 |
| --- | --- | --- | --- | --- |
| A | baseline | 原始 AFLB | 原始 AFLB | L1 |
| B | unconditioned | 无额外 C；仍有当前特征 Q/K | 窗口共享响应 | L1 |
| C | spatial | C 参与 Q/K | 窗口共享响应 | L1 |
| D | spectral | 无额外 C | C 生成窗口响应 | L1 |
| E | joint | C 参与 Q/K | 同一个 C 生成窗口响应 | L1 |
| F | joint_fft | 同 E | 同 E | L1 + FFT |

另加独立诊断对照 `mask_control`：保持原始 AdaIR 和三个 AFLB，仅把低频矩形
半宽/半高下限设为1个频点，避免空掩码；不加入任何新交互或损失。
**这是一个明确标记的干预，不是证明作者本意如此，更不是创新。** A仍完全不改。
需要时用同一数据/训练配方运行 `--arms baseline mask_control`，不要混进B/E的差值。

B—F 分配相同形状的子模块保证公共张量初始化一致，但关闭的条件分支显式冻结、
不参与前向与优化。`parameters.json` 分别报告总参数和有效可训练参数。
**这不是严格等计算量/有效参数量的实验**；论文还需要等容量普通局部算子对照及实测速率。
E 相对 C、D 的结果才能支持协同，不能用 E>A 单独证明。推理干预不是训练消融的替代。

默认尺寸下，原始 A 共28,784,824参数；V2的B—F各26,463,846总参数。
三个新模块合计337,202参数；B/C/D冻结关闭的条件子模块，有效训练参数分别为
26,356,658 / 26,427,442 / 26,449,894；E/F全部26,463,846参数参与训练。
这是功能模块的整体替换，不是通过增大参数量包装改动。

从零训练模式中，所有组共同使用原始 AdaIR 的随机主干初始化。新模块 a=0、b=1，原始 AFLB 的 para1=0，
从零启动时所有组初始输出一致；不是拟合过一个已训练 AdaIR。
第一步通常只有新输出缩放有非零梯度，随后内部参数开始学习，不是永久冻结。
另有下文明确标记的预训练迁移模式，两种初始化的实验不能混成同一消融表。

## 3. 数据：显式指定训练目录，不自动用压缩集

```text
TRAIN_ROOT/
  Denoise/                 BSD400 + WED 干净图，可递归子目录
  Derain/rainy/            rain-<id>.*
  Derain/gt/               norain-<id>.* 或与输入相同文件名
  Dehaze/synthetic/        可含 part1/...；<clean_id>_<参数>.*
  Dehaze/original/         <clean_id>.*
  Deblur/blur/             GoPro 输入，可递归子目录
  Deblur/sharp/            GoPro 目标，优先按相对路径配对
  Enhance/low/             LOL-v1 输入
  Enhance/gt/              LOL-v1 目标
```

只扫描指定训练根目录，**不读 data_dir 历史列表，不读测试目录，不回退到 data_reduced**。
扫描结果和所有配对写进 `data_manifest.json`。目录中数据是否完整、是否来自论文指定
版本，需要用户据数据来源和实际数量确认；本脚本不凭目录名声称完整或无泄漏。
清单摘要是路径/大小/mtime，不是跨训练测试的内容哈希去重审计。
输入目标尺寸不一致直接报错，不用 resize 掩盖配准问题。

原始采样倍数：三个噪声等级各×3，雨×120，雾×1，模糊×5，低光×20。
默认每轮遍历完整虚拟清单，洗牌且无放回；不再固定3072张，不采用五任务等概率。
`--max-train-samples` 仅用于明确标记的小规模 pilot，不能把此结果写成完整训练。
训练噪声默认15/25/50；五任务主表只报告25不意味着训练只用25。

默认 `--validation-fraction 0` 使用全部给定训练图像，仅保存 last，**不在测试集选最优**。
开发时可用 `.05` 划训练侧验证集，所有组共用清单；这时会保存 best + last。
同一干净图的不同噪声等级/雾浓度不跨 train/val；平铺 GoPro 文件只有保留序列前缀
时才能自动按序列分组（丢失序列信息的文件名需要先整理）。
这里的验证是固定中心裁块，不是完整测试图指标。正式论文从零训练的预算和比较
协议要一致；如最终重训使用全部训练图像，应事先固定轮次、用 last 测试。

## 4. 运行（脚本不会在导入或检查时训练）

激活 dl/服务器环境后先检查清单，无写入、无 GPU 操作：

```bash
bash scripts/run_conditional_aflb.sh \
  --train-root /path/to/full/Train \
  --arms baseline unconditioned spatial spectral joint joint_fft \
  --tag conditional-aflb-full-v1 --dry-run
```

六组串行从零训练，每组150轮，不自动测试：

```bash
bash scripts/run_conditional_aflb.sh \
  --train-root /path/to/full/Train \
  --arms baseline unconditioned spatial spectral joint joint_fft \
  --tag conditional-aflb-full-v1 \
  --epochs 150 --batch-size 4 --accumulate 8 --patch-size 128
```

默认有效 batch32、Adam(lr2e-4,betas0.9/0.999,weight_decay0)、15轮warmup、
预设余弦至1e-6、bf16、单GPU。**是共同的 paper-style 训练配方，不是声称逐位复现
官方发布脚本**：论文写Adam/150轮，历史训练文件存在AdamW/180轮调度等差异。
如选择恒定学习率，显式加 `--schedule constant --warmup-epochs 0`，所有组保持一致。
显存不足用 `--batch-size 2 --accumulate 16 --activation-checkpoint`，仍是有效batch32；
速度/峰值显存尚未在你的GPU上实测。所有组使用相同精度及梯度累积设置。

F的FFT损失作用于全部任务的RGB输出，真实/虚部L1，不是幅度损失或FFL。
使用 `128 * mean(abs(real_imag(fft2(error,norm='ortho'))))`，128裁块下默认
`--fft-weight .1` 等于系数0.1的未归一化复数FFT-L1；这不是新颖性主张。

### 当前本地优先方案：缩减集、共同迁移初始化、B/E各20轮

#### 已完成1024步拟合后的显式接受入口（当前推荐）

V2拟合已完成1024步，但未通过原0.15dB门槛。用户明确同意不再追加拟合，
接受该候选的残余损伤，转入有GT监督的正式B/E训练。
这不等于原门槛通过，也不是把拟合收益当作方法收益。

已接受的模块权重存放于：
`experiment_results/conditional_aflb_acceptance/transfer-v2-step1024.ckpt`。
旁边的JSON记录原拟合检查点哈希、来源配方、选择步数、各任务差值及接受原因。
原 `conditional-aflb-be-transfer-v2/preparation/report.json` 保持 `passed:false`，
不改写、不删除，也不接续旧代码的拟合优化器。

先检查新正式训练配方（不训练、不拟合）：

```bash
bash scripts/train_conditional_aflb_accepted.sh --dry-run
```

用户自行正式运行：

```bash
bash scripts/train_conditional_aflb_accepted.sh
```

新tag=`conditional-aflb-be-accepted1024-v1`；B/E从**同一个第1024步已接受权重**启动，
跳过教师及拟合，重新建立恢复训练Adam优化器，先B后E各20轮。
缩减集、3072次采样/轮、batch2×累积4、patch128、L1、主干2e-6/新模块2e-5、
恒定LR、0预热均不变。全部有效主干及输出缩放接口解冻；B关闭的条件参数仍冻结。
每组仍记录epoch0指标、best/last及每5轮报告，不自动按指标停训或降学习率。

续接正式训练用：`bash scripts/train_conditional_aflb_accepted.sh --resume`。
不要用旧 `run_conditional_aflb_be.sh --train-after-prepare` 代替，它仍是严格拟合入口。
接受文件的哈希进入正式配方；不同数据、初始化或训练预算不能静默接续。

下列导出命令仅用于复核流程，**已经存在的接受文件不会覆盖，也不需要重复运行**：

```bash
python -m experiments.conditional_aflb.accept_preparation \
  --preparation-dir experiment_results/conditional_aflb/conditional-aflb-be-transfer-v2/preparation \
  --output experiment_results/conditional_aflb_acceptance/transfer-v2-step1024.ckpt \
  --expected-step 1024 --accept-regression \
  --reason "Explicitly accepted step1024 residual migration damage for matched B/E training"
```

#### 尚未拟合的新实验：严格检查入口

下面这条包装脚本已改为预训练迁移模式，不再默认从零跑150轮，也不指向大数据目录。
先只读预检，**不会拟合或训练**：

```bash
bash scripts/run_conditional_aflb_be.sh --dry-run
```

先进行共同迁移拟合，**默认不会进入正式训练**：

```bash
bash scripts/run_conditional_aflb_be.sh
```

完整初始化检查通过后，用户才显式启动正式B/E训练：

```bash
bash scripts/run_conditional_aflb_be.sh --train-after-prepare
```

默认tag=`conditional-aflb-be-transfer-v2`，训练目录=`data_reduced/Train`，
源权重=`ckpt/adair5d.ckpt`。训练侧holdout10%，seed20261013，每轮3072次采样，
batch2×累积4=有效batch8，每轮1536微批、384次参数更新；patch128、workers2、bf16。
噪声仍为15/25/50，任务采样仍来自原始重复比例的虚拟清单，**不是五任务等量**。
B/E各20轮，均L1；主干2e-6、新模块2e-5，恒定学习率、0轮warmup。
这是小数据预训练迁移筛选，不是完整从零复现，也不承诺20轮充分收敛。

迁移过程：

1. 严格校验并加载原始AdaIR源权重，复制共同主干；三个新模块的a/b分别复制原
   para1/para2。原权重para2均值约0.0067/0.0237/0.0284，不能强制设为1。
   新融合输出投影缩小至随机初始化的1%，降低随机扰动；这不等于恢复了旧模块功能。
2. 仅在训练图上，让学生经过**自己的三个新模块和完整解码器**，拟合教师RGB输出
   及各尺度输出：`L_fit=L1(student_RGB,teacher_RGB)+0.05*normalized_stage_L1`。
   不是把教师的各层输入分别送进学生模块。RGB匹配不clamp，避免饱和掩盖异常。
   教师、学生主干及已复制a/b在拟合期冻结；梯度仍可穿过学生冻结的解码层到达早期
   新模块。不使用GT作拟合标签，不在验证/测试图反传。拟合LR默认2e-4。
3. 最多1024次拟合更新、每128次测固定验证裁块；按最差任务的PSNR差选择迁移候选。
   所有噪声等级和其他任务均不低于源模型超过0.15dB才放行。
   这只是迁移损伤容忍阈值，不代表模型等价、结构保护成功或性能提升。
4. **B/E共用同一次拟合结果**。条件Q/K输出层和频谱系数输出层为零，故E初始输出
   与B相同；这些输出层在E中可训练，不是永久关闭条件。B对应路径仍禁用。
5. 默认在此停止并报告。仅显式 `--train-after-prepare` 才会丢弃教师、解冻全部有效
   主干及a/b，建立全新的正式训练Adam优化器，然后依次训练B、E。

拟合成本只计一次，另行记录；它不是方法创新，不驻留推理网络，也不是给每组各自选
一个更有利的起点。微型诊断不替代完整初始化门槛，不能预先保证拟合一定通过。
若未通过，保留 `preparation/fit-last.ckpt` 和 `report.json`，**不自动放宽阈值或无限拟合**。
重跑同配方可续接保存的拟合检查点；正式训练已有last时需显式 `--resume`。
`preparation/prepared.ckpt` 只含迁移模块权重，不是可直接测试的完整模型。
各组 `initial_validation.json` 记录正式更新之前的指标，避免把追回迁移损伤当作涨点。
源权重可能已见过训练侧holdout，因此这里是续训诊断，不是严格未见数据的泛化评估；
测试集仍不参与拟合、训练或选最优。

小规模迁移诊断可单独运行，不会生成可放行的prepared权重：

```bash
python -m experiments.conditional_aflb.audit_transfer \
  --device cuda:0 --steps 16 --per-task 2 \
  --output-dir experiment_results/conditional_aflb_audit/my-transfer-probe
```

2026-11-26已做每条件2张的GPU诊断：V1的恒等接口使PSNR降至约4～6dB；复制a/b后
σ25去噪接近同批源权重，但16步后去雨/去雾/模糊仍落后约0.31/0.73/2.14dB。
**这只证实尺度修正重要，不代表完整迁移通过，更不是方法性能结论。** 不自动正式训练。
旧V1结果及源码快照保留于旧tag目录，V2不能续接V1拟合状态。

每5轮在验证图上对每个噪声等级和去雨最多8张做关闭/错位条件干预，记录PSNR变化
和输出RMS；不以平均PSNR变化小就单独认定路径无用。
每轮还记录GT定义的平坦、纹理、纹理梯度误差，去雨另有近干净结构和退化区域误差。
这些是验证代理指标，不是推理置信度；没有支持像素的区域不填伪造零误差。

中断后继续同一20轮配方：

```bash
bash scripts/run_conditional_aflb_be.sh --train-after-prepare --resume
```

不要对本20轮迁移配方直接加 `--epochs40` 接续，epochs变化仍属于新配方。
通用 `run_conditional_aflb.sh` 保留从零训练和分段执行功能：例如指定 `--epochs150
--until-epoch20`，后续同配方 `--resume --until-epoch40`；执行边界不改变调度总周期。
本B/E包装脚本不再使用150轮调度，也没有15轮预热。

读取B/E同轮、近5轮均值及结构误差对比（不再各挑一个最佳轮来混比）：

```bash
python -m experiments.conditional_aflb.report \
  --study-dir experiment_results/conditional_aflb/conditional-aflb-be-transfer-v2
```

报告脚本是只读，不自动判定创新有效、不停训、不改学习率。

只运行新方案：`--arms joint`。原始A需要当前配方下的公平结果，旧的AFEM/Star续训
不能直接填A；如已有严格匹配的A结果，可不重跑。
每5轮打印趋势，不自动停训，不根据指标自动降学习率（预设调度照常执行）。
遇到非有限损失/梯度立即报错，不保存伪完成轮次。
检测到GPU计算进程会拒绝启动，不会停止它；现有 observed_detail 作业完全不改动。

断点续训：重新运行**相同指令**加 `--resume`，恢复最近完整轮次、Adam状态、
随机数及预设学习率位置；未完成轮次重跑。不修改epochs改变余弦周期。
模型参数、采样、代码或数据清单变化会拒绝接续，需另开tag。
默认保存目录：`experiment_results/conditional_aflb/<tag>/<arm>/`。

## 5. 完整测试与条件干预

```bash
bash scripts/evaluate_conditional_aflb.sh \
  --ckpt experiment_results/conditional_aflb/conditional-aflb-full-v1/joint/last.ckpt \
  --data-root /path/to/test \
  --output-root experiment_results/conditional_aflb_tests \
  --result-name joint-last-full --save-images --resume-evaluation
```

默认完整LOL、BSD68σ25、Rain100L、SOTS、**全部GoPro**；FP32、RGB、项目既有
对称multiple16裁剪、确定性噪声协议。保存图片和PSNR/SSIM，每完成一个退化更新表。
这些是项目现有测试协议，可能与其他仓库的float噪声/Y通道等设置不同，应明确报告。
内存不足如选择 `--tile-size 256 --tile-overlap 32 --tile-tasks deblur`，所有组必须
采用相同分块协议；分块与整图并不保证等价，不能和整图结果混成一张公平表。
噪声扩展报告显式加 `--denoise-sigmas 15 25 50`。

有训练侧holdout时，将路径换成 `best.ckpt` 可测最优轮；默认无holdout不会捏造best。
`--intervention no_condition` / `shuffle_condition` / `uniform_spatial` /
`identity_spectral` / `bypass` 可做机制检查；分别使用新的 result-name，原始A和mask_control只支持native。
图24/74用于预先指定的定性/结构诊断，不用于反复挑测试最优权重。

## 6. 原始实现核查与研究限制

当前 `net/model_original.py` 的 MGB 使用 `int((h//128)*sigmoid(...))`，
128训练裁块下三个Fre特征边长16/32/64，`h//128=0`，低频掩码为空。
已核对官方仓库commit `ccb8b98e49614e07badd0641e5163fa7635c2f02` 的 `net/model.py`，
其完整 `FreModule.fft` 函数与本地AST一致，不只是相似表达式。
来源和原文件SHA256记录在 `official_provenance.json`；这只能证明公开代码行为，
不能反推作者发布权重的私有训练历史。论文第5页也写k=128，故不应随意改成2再声称
“恢复了论文实现”。原频带引导low为零，也不意味着交叉注意力之后的整个low分支为零。

本包A忠实保留这一代码；`mask_control` 是独立的非空下限干预。
正式宣称机制有效仍需这一对照结果，不能把掩码修复本身包装成贡献。
原始A与新模块同初始输出也不能证明训练后等价。

无需训练即可检查几何与非空频带响应（CPU合成数据）：

```bash
python -m experiments.conditional_aflb.audit_baseline
```

保存 `experiment_results/conditional_aflb_audit/baseline_mask.json`。
这个报告没有真实图像PSNR，不证明非空下限一定改善恢复。

必须检查：跨多图的背景结构误差、平坦区域退化残留、五任务完整PSNR/SSIM、
推理条件干预、等容量算子对照及多个随机种子。不能仅凭一个网格ROI或E>A
声称可靠结构解耦或足够论文创新。当前未进行正式训练、真实测试或GPU测速。
