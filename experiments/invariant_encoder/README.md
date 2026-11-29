# 跨雨／噪结构匹配编码器：受控验证原型

当前恢复结果存在雨纹与背景纹理混淆；这尚未证明某个编码器模块是唯一瓶颈。
本实验检验：改变编码器的匹配依据、并用同内容的不同退化训练它，是否能改善实际恢复。
它不是BaryIR、DIL或NLCL复现，也不把结构编码器输出直接认定为干净或可靠特征。

## 离线命令

```bash
# 检查所有配置／命令，不训练、不写结果
bash scripts/run_invariant_encoder.sh --dry-run

# 先做真实样本／梯度／显存预检（用户运行，临时权重不保存）
bash scripts/run_invariant_encoder.sh --arms match --preflight-only

# 只运行主实验；40轮，其中前8轮迁移
bash scripts/run_invariant_encoder.sh --arms match

# 默认依次排队control、paired、match三组，每组40轮
bash scripts/run_invariant_encoder.sh

# 关系监督尚需验证；仅在需要完整消融时显式加入第四组
bash scripts/run_invariant_encoder.sh --arms control paired match aligned

# 训练后测试并保存PNG；五任务，去噪sigma25，完整611张GoPro
bash scripts/evaluate_invariant_encoder.sh --arms match

# 同时测最优与最后，分别保存图片与指标；默认match组
bash scripts/evaluate_invariant_encoder_best_last.sh
# 单独测其一：--which best 或 --which last；其他组用 --arm paired 等

# 独立脚本：训练中断后也可用，不要求完成40轮
bash scripts/evaluate_invariant_encoder_best.sh
bash scripts/evaluate_invariant_encoder_last.sh
# 只检查现存权重及测试命令，不占GPU运行推理
bash scripts/evaluate_invariant_encoder_best.sh --dry-run
bash scripts/evaluate_invariant_encoder_last.sh --dry-run
```

这两个独立脚本默认读取`invariant-encoder-v1-match-40-seed20261013`目录；目录中的40是
原定训练上限，并不要求已经完成40轮。最优取验证选出的唯一balanced-best，最后取last中
最近一个完整保存轮次，中断时尚未保存的更新不包含在内。测试使用FP32，按低光照、
去噪sigma25、去雨、去雾、去模糊顺序运行；全部测试图像，GoPro完整611张，256分块、
重叠32仅用于GoPro。每个任务完成即更新指标，保存PNG，支持同权重和同协议断点继续。
两组输出分别在`evaluations/cart_ablation_invariant_encoder_match/match-best-full-test/`与
`evaluations/cart_ablation_invariant_encoder_match/match-last-full-test/`，相对于本实验结果目录。

不自动停止现有训练／评估；GPU忙时拒绝启动。中断后同一命令恢复完整epoch的AdamW、
调度器、抽样位置及迁移进度。自定义tag、epochs、学习率等参数在测试时保持一致。

## 初始化和实际结构

从已测试的三尺度双向空频融合第13轮last初始化：
`experiment_checkpoints/dual-fre123-s25-v1-dual-40-seed20261013/last.ckpt`。
来源哈希固定在配置中；旧训练包、权重和结果不修改。不要覆盖来源last。
不叠加尚未证明有效的FreRefine带间注意力实验。

只替换两个主编码器注意力：

- `encoder_level1.3.attn`，原分辨率，第一次下采样之前。
- `encoder_level2.5.attn`，1/2分辨率，第二次下采样之前。

```mermaid
flowchart TD
    X[退化图像] --> P[原Patch Embedding及编码器块]
    P --> S[阶段末端归一化特征]
    S --> C[轻量结构编码器：投影＋残差局部处理]
    C --> A[8×8结构参考关系A]
    S --> QK[继承原Q/K滤波]
    A --> QP[按A整理Q/K，最大强度0.25]
    QK --> QP
    QP --> CA[保留原通道相关性计算]
    S --> V[继承原V滤波]
    V --> O[原通道聚合及输出投影]
    CA --> O
    O --> D[下采样、后续编码与原解码路径]
    D --> F[保留软频带、单处TKSA、三尺度双向融合]
    F --> R[恢复图像]
```

结构表征通过`Q'=(1-alpha)Q+alpha*A(Q)`及同样的K更新，改变主路径的通道相关性；
alpha从0增至固定0.25，没有额外可学习gamma来关闭修正。V和通道聚合不被换成另一种算子。
后续网络仍可能降低匹配的作用，因此必须检查uniform/shuffle干预，不能只看辅助KL。
参考权重排除自身；边界padding被屏蔽，单像素极端情况退回自身。
没有新增整套并行编码器，其他MDTA、GDFN、跳连和输出接口保留。

CPU原型检查发现：直接把两个MDTA的V改为空间聚合，在5张固定验证裁块上造成约7～24dB
未训练损伤，干净关系也未追回。因此放弃该原型，当前版本保留通道聚合，只改变Q/K构造。
这不证明0.25是最优强度，也不证明关系可靠性一定是性能瓶颈。
当前完全启用版本在这5张裁块上的初始化变化约−0.017～+0.037dB；干净代理关系的收益不稳定。
记录见[CPU初始化诊断](../../research/invariant_encoder_initial_audit_20261102.json)。

## 四组对照

| 组 | 数据 | 编码器结构 | 损失 |
| --- | --- | --- | --- |
| control | 独立雨／噪样本 | 原编码器 | 最终图像L1 |
| paired | 一部分同内容雨／噪配对 | 原编码器 | 最终图像L1 |
| match | 与paired相同 | 两处结构匹配注意力 | 最终图像L1 |
| aligned | 与paired相同 | 与match完全同参数、同初始化 | L1＋受限关系KL |

默认不自动排队aligned：当前5张裁块的干净RGB描述关系没有稳定提高恢复，不能预设该代理
适合当监督。aligned代码是可选验证组，不应仅因KL能够下降就作为推荐训练方案。

四组共同解冻整个编码器、Latent、Decoder和频率模块；只冻结原已不执行的旧末端聚合。
所以paired/match/aligned相对control的差异不会被“只给某组解冻编码器”混淆。
这不是重跑官方AdaIR，而是以当前dual载体进行同预算比较。

## 数据与预算

每轮3072张输入、1536微批、384次更新；batch2、累积4、patch192、BF16。
每个任务按整数配额分配约20%，多余两张随epoch轮换，去噪仅sigma25。
20%的微批为同内容雨／噪对：从训练雨图及其GT取同一裁块和增强，再从GT生成sigma25噪声。
因此约10%的全部输入是新增噪声视图，替换一半噪声任务抽样；另一半继续使用原去噪库存。
**图像前向预算不增加，但噪声的内容分布发生变化，所以paired数据对照不可省略。**
control在相同任务槽位使用独立噪声图；所有组的任务顺序、普通样本及普通增强保持一致。
重复抽样仍使用不同裁块；按(epoch,position,index)重建完整epoch，支持原生续训。
新增噪声视图只使用训练雨图GT。沿用原场景划分；370个固定验证条件和标准测试集不改变。
已有按任务划分的协议不等价于对跨数据集所有潜在重复内容进行全球去重。

## 监督的作用及边界

在aligned的配对微批上，用GT的局部对比度＋RGB／亮度兼容性描述产生同一窗口关系目标。
同一内容的雨图和噪声图接受相同目标，但V和预测修正不被强迫相同。
这些固定描述只是结构代理，不是精确语义对应；被严重遮挡的结构可能无法从单图推断。
推理只输入退化图像；GT只用于训练损失及显式标记的oracle诊断。

辅助分支在主前向结束后，用缓存的、停止梯度的特征重新计算同一个结构编码器。
因此辅助梯度只更新结构头，不回传到整个主干；恢复损失仍通过实时Q/K和V更新编码器。
lambda上限0.01，前2轮渐入；辅助标量损失最多占该批L1的5%。
这**不是梯度范数上限**；日志额外记录匹配头和编码器梯度，需结合离线梯度诊断检查。

学习率恒定：主干（含早期编码器）2e-6，原频率参数5e-6，匹配头／已有适配参数5e-5。
每组新建AdamW；数据流默认从原载体40轮＋dual13轮之后的epoch53继续。
原QKV、通道注意力温度和输出投影完整继承，结构stem从原Q投影初始化。
前8轮将Q/K结构预处理强度从0增至0.25；第0步严格等于来源，完全启用不保证无损。
8轮是待验证预算；它不是已证明最优的迁移长度，也不保证小数据集能够追平。

## 如何判断是否值得继续

入口的GPU预检对每任务一个真实验证裁块记录来源、完全启用、干净关系oracle结果，并做4次
临时配对更新检查实际梯度和显存。正式训练重新加载来源，不保存预检权重。
oracle只替换结构关系，不直接改写V；多个阶段同时干预仍会改变后续特征。
若oracle没有改善，不能只靠增加KL权重，应进一步做单阶段干预检查关系和算子是否适配。

每轮记录五任务PSNR/SSIM，以及雨／噪的平坦区、纹理区、梯度误差和近干净背景损伤。
区域定义由GT构造，是诊断代理，不是语义雨纹标签；不参与选优。
每5轮报告两组窗口，不自动停训或降LR；完全迁移后，每5轮在固定少量验证样本上记录：
原MDTA替回、uniform、shuffle、干净关系oracle，以及分别干预两个编码阶段。
只从完全迁移后按五任务等权平均选一个balanced-best，并保存last；不按测试集挑轮次。

完整迁移后的共享优化诊断（只算梯度，不更新权重）：

```bash
bash scripts/diagnose_invariant_encoder.sh \
  --ckpt experiment_checkpoints/invariant-encoder-v1-match-40-seed20261013/last.ckpt \
  --output experiment_results/invariant_encoder/invariant-encoder-v1/gradient-audit.json
```

记录雨／噪与其他任务在encoder_shared、matching、decoder_shared上的梯度余弦，
以及辅助与恢复梯度的方向、加权范数比例。每任务默认2张，不能据此认定持续冲突；可增加样本。
支持`--device cpu`，速度较慢。不要通过这些验证诊断反复选择测试集表现最好的结构。

主要结论必须同时包含：去雨残留减少且背景误改下降、去噪误差和纹理损伤改善，
并报告去雾／低光照／去模糊代价。如果只看到KL下降、干预无效或PSNR不变，不支持机制有效。

结果：`experiment_results/invariant_encoder/invariant-encoder-v1/{arm}/`。
权重：`experiment_checkpoints/invariant-encoder-v1-{arm}-40-seed20261013/`。
