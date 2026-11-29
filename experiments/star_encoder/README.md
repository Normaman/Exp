# 主编码器 StarIR 恢复块替换

本实验从 **TKSA＋软频带第40轮** 初始化，不从空频双分支、cross或最近match版本继续。
正式训练由用户离线运行。训练、拟合、评估入口不会停止其他进程；GPU忙时拒绝启动。

## 修改内容

主编码器的 `encoder_level1.2`、`encoder_level1.3`、`encoder_level2.4`、
`encoder_level2.5` 四个完整块替换为：

```text
输入 → LN → StarModule → 残差相加 → LN → DFFN → 残差相加
             ├─ Q：8×8频率滤波＋归一化
             └─ V：空间门控
             两路乘法 → 通道调制 → 输出投影
```

新块输出直接参与主编码路径、下采样和跳跃连接。选中块不保留执行中的原MDTA。
不是新增辅助编码器、专家或Q/K可靠度分支。其余编码块、Latent、Decoder、三个软频带、
FreRefine和已有单处Decoder TKSA保留。所有参与计算的主干及新块解冻。
仅冻结soft-mask路径不执行的旧`fre*.conv/score_gen/rate_conv`兼容参数。

| arm | 四个主编码块 | 滤波 |
| --- | --- | --- |
| star | StarModule＋DFFN | 两处8×8窗口频率响应 |
| spatial | 相同投影、门控、通道调制和前馈 | 两处7×7深度卷积增量 |
| control | 原MDTA＋GDFN | 原结构继续训练 |

star/spatial共享头部初始化，频率/空间增量均从0开始；报告实际参数差异，
不声称完全相同参数/FLOPs/速度。频率响应由输入共享，不能认定自动分离雨丝与纹理。

来源为[StarIR官方实现](https://github.com/c-yn/StarIR/blob/main/All_in_One/net/model.py)，
MIT代码及提交固定在`third_party/starir_reference`。窗口整齐、FP32、非单位响应时，
与官方StarBlock比较输出和全部参数梯度。适配采用`W=1+delta`参数化及非8倍数padding；
对delta的权重衰减与官方对W的衰减不同。空间对照使用零padding，频域窗口具有不同边界行为。

## 必须先检查迁移

LayerNorm和GDFN卷积完整继承；DFFN单位响应初始等于GDFN。
StarModule只复制MDTA的Q/V投影及输出投影，**完整算子并不等价**。
直接替换可能造成严重损伤，不能把无损DFFN初始化误认为整个StarBlock无损。
已做CPU只读审计：每任务一张固定验证裁块，未经适配时去雨约-0.57dB、去雾约-8.79dB、
低光照约-15.69dB。这是迁移损伤证据，不是训练结果；不建议直接绕过准备门槛长训。

准备阶段只更新四个替换块，用训练输入下来源块的I/O作为目标，不用GT恢复目标。
其余网络及来源教师冻结；正式恢复训练时不运行教师，也不增加蒸馏损失。
准备阶段最多2048次模块更新，每128次检查，每任务4个固定训练侧验证裁块；
默认至少256步后可结束，连续4次检查没有改善则结束拟合。
这只约束拟合，不会自动停止正式恢复训练或降低其学习率。
任一任务平均初始化PSNR损失仍超过0.15dB时，停止进入正式长训，输出失败报告。
0.15dB是迁移检查门槛，不是已证明最优设置；小样本通过也不保证整图无损或后续提升。
拟合可在同配置下从最近检查点恢复；它的额外算力和执行步数单独记录，
不能将star/control差异全部解释为结构贡献。

## 用户离线命令

```bash
# 只检查配置与命令，不拟合、不推理、不训练，也不写结果
bash scripts/run_star_encoder.sh --dry-run

# 先只做Star组的有限功能适配与初始化检查，不启动正式恢复训练
bash scripts/run_star_encoder.sh --arms star --phase prepare

# Star组正式实验：自动复用通过检查的准备权重；中断后同命令续训
bash scripts/run_star_encoder.sh --arms star

# 一条命令依次准备并训练star、spatial、control三组
bash scripts/run_star_encoder.sh

# 只读CPU初始化审计：不拟合、不更新参数
bash scripts/run_star_encoder.sh --arms star --phase audit --device cpu

# 训练后同时测验证最优与最后完整保存轮，保存PNG，完整611张GoPro
bash scripts/evaluate_star_encoder.sh --arms star
# 只测其一
bash scripts/evaluate_star_encoder.sh --arms star --which best
bash scripts/evaluate_star_encoder.sh --arms star --which last
```

默认每组正式40轮、每轮3072输入/1536微批/384次更新、batch2、累积4、patch192、BF16。
五任务独立抽样，各任务期望20%，去噪只sigma25；没有match实验的同内容雨噪配对。
抽样流从来源第40轮之后继续，相同组看到相同训练抽样和裁块；拟合用独立epoch流。
主干2e-6、原频率参数5e-6、新频率响应/内部归一化/空间门控/通道调制及既有适配参数5e-5。
继承的Q/V投影、输出投影、外层LN和GDFN卷积使用主干学习率。
恢复训练学习率恒定，最终L1，每5轮报告，不自动停训或降LR。
这些是共同实验设置，不是已验证最优的学习率和轮数。

## 验证与选优

每轮原370个固定192中心裁块，用FP32和与测试相同的RGB浮点PSNR/SSIM实现；仅观察趋势。
每5轮使用训练侧留出场景的固定整图子集：噪声100、雨20、雾32、模糊8、低光48，共208张。
优先覆盖不同场景后才补同场景样本；整图保留16倍数裁边，去噪为整图seed0固定噪声，
只有GoPro使用256/32分块。这个子集不含标准测试集，但不保证对来源官方预训练历史也未见。

**最终best只按这208张整图的五任务等权平均增益选择，裁块峰值不参与选优。**
来源和官方同图FP32基线缓存一次并检查协议；首次训练前会同时记录裁块/整图初始化结果。
准备门槛使用的20个裁块不能代替整图验证。
每组只保存一个best和last；非整图评估轮不更新best。最新完整轮次可原生恢复Adam、
恒定调度器、采样epoch和Lightning循环，不改写旧检查点头部。

每5轮还做雨噪小样本干预：频率响应设为1、关闭通道调制、单独干预L1/L2。
背景结构、纹理、雨影响区域误差和滤波梯度分别记录。仅有梯度/输出变化不代表有效。
最终测试顺序为低光照、去噪sigma25、去雨、去雾、去模糊；FP32、保存PNG、完整GoPro，
结果名带权重轮次，支持同权重同协议断点继续。正式测试不用来选结构和训练轮次。

结果：`experiment_results/star_encoder/star-encoder-v1/{arm}/`。
权重：`experiment_checkpoints/star-encoder-v1-{arm}-40-seed20261013/`。
准备文件在每组结果的`preparation/`，失败时先检查`before_fit.json`及`report.json`，
不要仅增加正式训练轮数。设计背景见`research/star_encoder_replacement_plan.md`。
