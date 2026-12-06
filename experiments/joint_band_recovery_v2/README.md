# V2：完整宽度恢复信息与独立局部匹配

这是 `joint_band_recovery` 20轮之后的新架构，不覆盖旧代码、权重和结果，默认只训练 proposal。
仍从 **AFEM组合版 best26** 启动，不接着训练V1受损模型。新Fre形状不同，不能原生续训V1。

## 针对的观察

V1第20轮，固定10张去雨验证裁块：禁止跨子带 -0.1515 dB、均匀注意力 +0.0328 dB、
打乱条件 -0.00015 dB、关闭修正 +0.0594 dB。这提示有交互依赖，但没有证明学习到的
参考选择有效；推理干预不是完整训练消融，也不能证明容量不足就是唯一原因。

## 三尺度完整替换

- 外部Star编码器、单块TKSA、瓶颈RFEM/AFEM及其余主干保留并联合更新。
- 三个Fre均不含旧FFT软频带、前端引导CA、FreRefine、末端CA。
- 当前恢复特征Haar分成四个有符号子带。V宽度保留384/192/96，Q/K宽度192/96/48。
- proposal用共享于四子带的局部匹配编码器：1x1投影、两层3x3深度卷积和GELU，
  在每个子带的5x5邻域生成Q/K。该表征未经验证不能称为可靠或干净结构。
- RGB经对应Haar子带条件编码，只产生有界的Q/K关系偏置，不进入内容Q/K或V。
- 每个4x4子带窗口内对4个子带共64个位置联合聚合，再与移位窗口结果对齐平均。
- 四个独立全通道读出产生修正，逆Haar后经原para1/para2写回。没有独立恢复器绕过聚合。
- 一个零初始化读出，原非零para1及已校准para2保留；首步先打开读出，随后Q/K/V获得梯度。
  初始化等于原接口的skip-only，不等于完整源模型，也不强求拟合旧行为。

## 消融（不自动排队）

| arm | 实际配置 | 用途 |
| --- | --- | --- |
| wide | 加宽Q/K/V，仍由当前子带拼接RGB条件直接生成Q/K | 容量控制；不是只加宽V |
| match | 完整V＋独立局部匹配，RGB偏置乘0 | 不依赖RGB条件的匹配基线 |
| shared | match结构＋整图空间平均的RGB条件偏置 | 相同参数的共享条件控制 |
| proposal | match结构＋空间变化的RGB条件偏置 | 默认方案 |

match/shared/proposal参数形状完全相同。match的RGB偏置保留同构计算图但梯度为0，
是有意关闭，不宣称这些参数在该消融组发挥作用。wide与proposal并非严格等参数，
不能将其差异全部归为单一因素。与V1比较也同时改变了Q/K和V宽度。

## 自己启动，不自动训练

服务器：

```bash
cd /root/Exp
bash scripts/run_joint_band_recovery_v2_server.sh --dry-run
bash scripts/run_joint_band_recovery_v2_server.sh
```

本地：`bash scripts/run_joint_band_recovery_v2.sh`。默认20轮，每轮3072样本、有效batch8、
384次更新；patch192、五任务均匀、去噪仅sigma25、L1。主干5e-6，保留模块1e-5，
新Fre5e-5，恒定LR，无自动降LR或按指标早停。服务器batch8/累积1，本地batch2/累积4。
已在4090完成batch8的BF16合成输入前后向检查（无优化器更新）：峰值allocated约4.31 GiB，
reserved约5.19 GiB。未包含Adam状态、加载器、验证和保存，不等于正式训练峰值或整轮耗时。
若实际启动遇到显存不足，可在首次正式启动前选择batch4/累积2并用新tag。

结果在 `experiment_results/joint_band_recovery_v2/joint-band-recovery-v2-4090-v1/`；
权重在 `experiment_checkpoints/joint-band-recovery-v2-4090-v1/`，只保留平均最优和last。
终端显示并同步写console.log。首次更新前检查完整固定验证集及raw幅值。
每5轮报告两组5轮均值；在固定10雨/10噪裁块记录no_cross、uniform_attention、
identity_references、shuffle_condition、no_condition、shared_condition、off。
这些条件与参考干预必须结合PSNR、结构保护及退化残留解释，不能强迫条件有效。

对照需要分别手动执行，并使用独立tag，例如：

```bash
bash scripts/run_joint_band_recovery_v2_server.sh --arm wide --tag joint-band-recovery-v2-wide-4090-v1
bash scripts/run_joint_band_recovery_v2_server.sh --arm match --tag joint-band-recovery-v2-match-4090-v1
bash scripts/run_joint_band_recovery_v2_server.sh --arm shared --tag joint-band-recovery-v2-shared-4090-v1
```

只有显式执行命令才会训练，默认不会重跑原AdaIR或A/B/C重置实验。

## 测试与原生续训

```bash
bash scripts/run_joint_band_recovery_v2_server.sh --resume
python -m experiments.joint_band_recovery_v2.evaluate \
  --ckpt experiment_checkpoints/joint-band-recovery-v2-4090-v1/last.ckpt \
  --data-root /实际测试集目录 --tasks enhance denoise derain dehaze deblur \
  --max-images 0 --save-images \
  --tile-size 256 --tile-overlap 32 --tile-tasks deblur --tile-batch-size 1
```

测试可加 `--intervention no_condition --levels 1 2 3` 等干预，使用独立结果名。
原生续训只接受同配置、本组完整epoch的last；不加载V1或旧AFEM优化器状态。
不新增混合退化训练数据，不声称已经具备局部混合退化恢复能力。

## 已完成的实现验证

- 本地新旧两组共31项测试通过；服务器新版22项通过，包括小尺寸/奇数尺寸/batch2、
  BF16、两次反传、条件影响偏置而非内容Q/K、消融等价性及原生权重版本检查。
- 严格加载AFEM组合权重，非Fre及接口缩放hash与V1起点一致。proposal参数28,095,691，
  wide为28,102,783；shared/match/proposal形状与参数量相同。
- 五个真实验证裁块初始化检查正常，与V1的skip-only初始化一致，平均相对完整AFEM
  为-0.14217 dB。只是小样本初始化检查，不是训练收益；首次启动仍检查完整370裁块。
- 本地报告：`experiment_results/joint_band_recovery_v2/audits/initial-cpu-5crops-v2-20261204.json`。
  服务器显存报告：`experiment_results/joint_band_recovery_v2/audits/server-batch8-smoke-20261204.json`。
- 未启动正式训练，没有修改或删除旧实验权重。
