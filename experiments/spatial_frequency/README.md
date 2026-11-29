# 显式空频交互：联合 Q/K 与双分支交换

两条路线在 **fre1/fre2/fre3 三个尺度**均实施。共同起点是已完整测试的
软频带＋单处TKSA最优权重 `soft-tksa-extension-v1-b2-soft-40-seed20261013/best-balanced.ckpt`。
保留已训练软频带、`decoder_level1.2.attn` TKSA、频带交叉注意力、FreRefine、其余主干。
另一个实验的全Decoder尺度TKSA没有叠加进来，其收益需独立验证。

真实替换点是各 FreModule 的最终 `channel_cross_agg`：由通道交叉注意力换为空间聚合。
原模块保存为冻结迁移／干预参考，迁移结束后不执行。不是新增整套编码器，也不是第三编码器。

`S` 是当前解码恢复特征；`L/H` 是软频带分析、逆FFT和原频带交叉注意力产生的对齐特征。
它们具有相同H×W坐标；`F=FreRefine(L,H)`。不是直接对FFT复数索引做空间注意力。
下图只画一个尺度，三个尺度各有独立参数。原 para1/para2 残差接口及GDFN保留。

## 路线一：空间／频带共同生成 Q/K

```mermaid
flowchart LR
    S["当前空间特征 S"] --> C["拼接 S、L、H<br/>条件编码器"]
    L["低频引导特征 L"] --> C
    H["高频引导特征 H"] --> C
    C --> Q["Q：查询位置"]
    C --> K["K：局部及池化全局参考"]
    L --> F["保留已训练 FreRefine"]
    H --> F
    F --> V["V：待聚合的频带恢复特征"]
    Q --> A["局部＋全局联合 Softmax<br/>查询记忆校准"]
    K --> A
    A --> O["按关系聚合 V<br/>输出投影"]
    V --> O
    O --> R["接回原模块残差接口"]
    S --> R
```

`Q=Wq(C(S,L,H))`，`K=Wk(C(S,L,H))`，`V=Wv(F)`。
频带条件直接影响空间参考关系。匹配分支与值分支来源分开；关闭／打乱匹配条件时，
V保持不变。Q/K是空间token匹配，和TKSA的通道关系选择不同。

## 路线二：独立双分支、双向交换

```mermaid
flowchart LR
    S["当前空间特征 S"] --> SP["空间分支<br/>点卷积＋深度卷积＋残差"]
    L["低频引导特征 L"] --> FP["频带分支<br/>已训练 FreRefine"]
    H["高频引导特征 H"] --> FP
    SP --> QS["空间查询 Qs"]
    FP --> KVF["频带参考 Kf / Vf"]
    QS --> SF["空间分支检索频带分支"]
    KVF --> SF
    FP --> QF["频带查询 Qf"]
    SP --> KVS["空间参考 Ks / Vs"]
    QF --> FS["频带分支检索空间分支"]
    KVS --> FS
    SF --> SU["更新后的空间特征"]
    SP --> SU
    FS --> FU["更新后的频带特征"]
    FP --> FU
    SU --> M["拼接＋输出投影"]
    FU --> M
    M --> R["接回原模块残差接口"]
    S --> R
```

先得到 `S0=S+Conv(S)`、`F0=FreRefine(L,H)`，再并行计算
`S1=S0+Attn(Q(S0),K(F0),V(F0))` 和
`F1=F0+Attn(Q(F0),K(S0),V(S0))`，最后输出 `P([S1,F1])`。
两次交换读取相同的交换前状态，避免更新顺序造成不同机制。
两分支确实承担恢复聚合，不是只给原分支乘权重。

## QuReC 的借鉴范围

复用用户提供QuReC代码中局部3×3／池化全局候选的联合softmax和查询记忆校准思路。
池化全局网格上限7×7，采用纯PyTorch算子。当前**没有CLIP文本原型、任务分类或均衡辅助损失**；
路线一以实际空间／频带特征生成关系，是针对AdaIR的改造，不是完整QuReC复现或已证明的新机制。

## 比较与训练

| arm | 内容 | 能回答的问题 |
| --- | --- | --- |
| control | 原软频带＋TKSA，同预算续训 | 训练分布调整／继续训练能带来多少收益？ |
| spatial | 与joint完全同参数算子，Q/K只接收S（输入三个位置均为S），V仍为F | 仅增加空间聚合是否足够？ |
| joint | 路线一，Q/K接收S/L/H | 频带条件对参考匹配是否有额外价值？ |
| dual | 路线二 | 双分支处理与交换是否带来收益？ |

spatial/joint的参数数量、计算拓扑、初始化随机数相同，输入条件不同。
dual容量更大，不是严格等参数对照；若dual胜出，需补双分支无交换独立训练和容量匹配对照。
在线关交换、打乱、屏蔽分支只用于依赖性诊断，不能替代独立训练消融。

共同设置：五任务 `denoise_25/derain/dehaze/deblur/enhance`，默认每任务20%；
相同场景划分、370个固定验证条件；3072抽样/轮、1536 microbatches、384更新；
patch192、batch2、累积4、BF16；40轮恒定学习率，Decoder＋Latent＋频率模块解冻。
LR：主干2e-6、频率5e-6、软频带头/TKSA混合权重/新融合5e-5。L1 only。
所有组从相同权重新建AdamW；不复用另一个组或旧任务分布的Adam状态。
本实验内部原生续训完整恢复Adam、调度器、数据抽样序列和融合进度。

## 初始化与迁移

新融合输出头零初始化；前1536个成功更新（4轮）为有限迁移：
`A=(1-alpha)*OldCA(S,F)+alpha*NewFusion(...)`，之后只计算NewFusion。
保留的旧CA冻结，FreRefine等共享模块继续训练；不永久保留旧CA并行输出。
第0步与旧最优模型输出一致，**不代表纯替换初始无损，也不保证迁移后追平**。
GPU预检记录每任务固定真实验证裁块在alpha0和裸alpha1下的PSNR，避免隐藏替换损伤。
新输出头先学习，条件编码器和校准记忆随后获得梯度；预检用四次临时更新检查传播。

## 一个命令离线跑

```bash
# 默认依次control、spatial、joint、dual，每组独立40轮
bash scripts/run_spatial_frequency.sh

# 只排队两条路线，后续结论仍需上述对照
bash scripts/run_spatial_frequency.sh --arms joint dual

# 仅预检或打印；不启动正式训练
bash scripts/run_spatial_frequency.sh --preflight-only
bash scripts/run_spatial_frequency.sh --dry-run

# 完整五任务测试，保存PNG，去噪仅σ25，默认完整GoPro
bash scripts/evaluate_spatial_frequency.sh

# 分组测试
bash scripts/evaluate_spatial_frequency.sh --arms joint dual
```

每轮记录绝对PSNR/SSIM，按五任务等权ΔPSNR选一个纯替换balanced-best，另存last。
不设置单任务回退门槛，不自动降LR或停训；每5轮打印完整窗口均值。
每5轮在每任务2个固定验证样本上关闭／打乱条件或交换，记录PSNR变化和输出RMS变化。
测试集不参与选择；24/74只可用于事后可视化。

结果目录 `experiment_results/spatial_frequency/spatial-frequency-s25-v1/`；
权重目录 `experiment_checkpoints/spatial-frequency-s25-v1-{arm}-40-seed20261013/`。
保留旧实验和权重，检测已有项目训练/评估时退出，不终止其他任务。
