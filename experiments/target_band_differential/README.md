# 目标子带驱动的幅值标定与有符号差分交互

独立的30轮实验，完整替换三个Fre，不覆盖此前joint-band V1/V2结果。
默认只训练proposal，不排队运行对照，不启动或停止其他训练。
默认模型总参数28,575,991，四个消融配置参数量和张量形状相同。

## 改动对应什么观察

V2第10轮诊断中，去雨依赖跨带连接，但均匀聚合优于学习注意力；小样本fre3修正
受LL来源主导。此次检验幅值失衡、目标区分及消息形式，而不是认定已经找到唯一原因。
小样本推理干预只能提供线索，不能证明差分机制必然涨点。

## 实际计算

1. 当前恢复特征S经固定Haar得到四个有符号特征子带Z。它们不是已知干净/退化类别。
2. 局部匹配编码器共享于四带，但四个目标各有独立Q投影，四个来源各有独立K投影。
   匹配编码器有5x5子带邻域上下文，Q/K宽度192/96/48；V完整保留384/192/96通道。
3. 每个位置、每个目标、每个注意力头预测四个源子带的3x3邻域核，中心偏移不参与。
   使用tanh有符号权重并按绝对值和归一化，不是softmax正权重平均。
4. 传递的是每个源自己的邻域差分 V_s(p+delta)-V_s(p)，不是将LL原值直接搬进目标带。
   源尺度sigma_s由5x5滑动窗口的空间方差统计产生，跨通道平均，最小1e-3；先除源尺度，
   聚合后乘目标特征的对应局部尺度。标定统计stop-gradient，V本身保持梯度。
5. 四个目标的完整通道读出把消息转换为更新。目标/源变换采用源投影与目标读出的因子化
   组合，不宣称有16套完全独立的大通道投影。
6. LL另有基于局部均值的1x1读出，允许亮度/均值修正。均值读出输入保留梯度；没有独立
   高频恢复器绕过交互。逆Haar后用保留的para1/para2写回。

每头局部消息为：

`M_t(p) = sigma_t(p) * sum_{s,delta!=0} k_ts(p,delta) * (V_s(p+delta)-V_s(p))/sigma_s(p)`

不强迫各带等权，不将核权重称为可靠度。不保留V2中尚未证明有效的RGB关系偏置。
Fre的RGB参数只保留接口形式，实际条件来自当前恢复特征，推理不需要任务标签。
不是A-A0注意力差分，没有乘法双零门控；每个更新读出和并行LL均值读出初始化为0，
首步先更新读出、后续Q/K/V获得梯度。初始化仍是原接口skip-only，不等价完整AFEM源模型。

外部Star编码块、TKSA、瓶颈RFEM/AFEM和剩余编解码器保留。Fre不再有原FFT软频带、
引导CA、FreRefine或末端CA；外部AFEM/Star可能仍包含频域运算，不声称整网无FFT。

## 启动：只给脚本，用户自行训练

服务器：

```bash
cd /root/Exp
bash scripts/run_target_band_differential_server.sh --dry-run
bash scripts/run_target_band_differential_server.sh
```

本地：`bash scripts/run_target_band_differential.sh`。

- AFEM组合版best26重新初始化，不继续训练已损伤V1/V2，不使用StarIR整网权重。
- 30轮，每轮3072个训练裁块；有效batch8，384次更新/轮，共11520次更新。
- 服务器batch8/累积1，patch192；本地batch2/累积4，patch192。
- 五任务均匀、去噪仅sigma25、固定10%分组验证、L1；不新增局部混合退化数据。
- 全部有效主干解冻。恒定LR：主干5e-6、保留模块1e-5、新Fre5e-5。
- 没有教师拟合，不自动降LR或按指标早停。非有限值/灾难性初始幅值会报错。
- 有其他项目训练/评估时启动会报错，不会自动停止它们。

新算子显存需要按实际配置检查，不能沿用旧V2峰值。若尚未正式启动且batch8显存不足，
可选择新的tag及`--batch-size 4 --accumulate-grad-batches 2`，有效batch与更新数不变。

结果：`experiment_results/target_band_differential/target-band-differential-4090-v1/`。
权重：`experiment_checkpoints/target-band-differential-4090-v1/`，只保存平均最优及last。
终端进度同步写console.log，另有history.json、gradient_history.json、five_epoch_report.json。
首次真实更新前评估完整370个固定验证裁块及raw幅值。每5轮比较两组5轮平均，仅汇报。

## 对照设计

四组参数形状和参数量相同；仅改变消息计算规则，初始化输出相同，不自动运行对照。

| arm | 与proposal的区别 | 问题 |
| --- | --- | --- |
| raw | 改传邻域值减局部均值，不减源中心值 | 配对差分是否必要？不是旧V2的精确复现 |
| uncalibrated | 不除源尺度/不乘目标尺度 | 幅值标定是否有效？ |
| positive | 邻域消息核权重限制非负并归一化 | 额外允许负邻域权重是否有用？ |
| proposal | 有符号、标定、配对差分 | 完整新模块 |

positive因为仍使用差分，整个有效空间算子仍可能含负中心项；不能把它说成不能抑制的
纯正卷积。raw与proposal均分离局部均值，比较的不是额外增加DC分支的作用。

可单独手动执行，例如：

```bash
bash scripts/run_target_band_differential_server.sh --arm positive --tag target-band-differential-positive-30-v1
```

与此前20轮V2比较需同时报告匹配更新数的第20轮；不能把新增10轮收益全部归于结构。
原AdaIR续训已有，不默认重跑，也不重做A/B/C重置实验。

## 干预与机制记录

每5轮固定10雨/10噪裁块：no_cross、uniform_kernel、positive_kernel、raw_values、
no_calibration、shuffle_kernel、shared_query、no_ll_source、no_dc、dc_only、off。
记录负权重比例、跨带绝对权重、目标核差异、LL来源消息RMS、整体消息RMS、
LL/高频/DC更新幅度与最终有效写回幅度。RMS可以相互抵消，不能解释为可加的能量份额。
干预不能代替配对训练消融；仍需检查结构区域和退化影响区域的实际恢复误差。

## 原生续训与公开测试

```bash
bash scripts/run_target_band_differential_server.sh --resume
python -m experiments.target_band_differential.evaluate \
  --ckpt experiment_checkpoints/target-band-differential-4090-v1/last.ckpt \
  --data-root /实际测试集目录 --tasks enhance denoise derain dehaze deblur \
  --max-images 0 --save-images \
  --tile-size 256 --tile-overlap 32 --tile-tasks deblur --tile-batch-size 1
```

公开测试支持`--intervention no_calibration --levels 3`等单尺度干预；用独立结果名。
只接受本架构、本组完整epoch保存的原生断点；改变epoch上限、数据或优化配置需要显式
设计续训，不会偷偷改配置继续。当前只提供实现，不宣称创新成立或性能已改善。

## 本次交付验证

- 本地新旧模块合计54项测试通过，服务器新版23项通过。
- 实际AFEM组合权重严格加载，非Fre及para1/para2哈希与此前实验一致。
- 5个真实验证裁块的初始化输出正常，与旧V1/V2的skip-only起点一致；这不是恢复收益。
  报告：`experiment_results/target_band_differential/audits/initial-cpu-5crops-20261204-v1.json`（本地）。
- 服务器脚本dry-run及文件哈希核验通过。旧V2训练占用GPU，因此没有同时进行新算子的
  batch8显存实测，没有停止旧任务，也没有启动本组正式训练。
