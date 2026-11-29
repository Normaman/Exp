# QuReC 思路：替换主解码器注意力

本实验直接替换 `decoder_level1.2.attn`，即全分辨率主解码器第 3 个
TransformerBlock 的通道注意力。原 GDFN、其余 TransformerBlocks、三个
FreModule 和已训练的跨尺度上下文编码器保留。没有新增第三编码器，也不是在
原注意力输出后永久叠加一个修正分支。先在一个真实主路径位置验证机制，再决定是否扩大替换范围。

共同起点为 `cross-scale-encoder-v1-cross-40-seed20261013` 的验证最优权重，
默认第 18 轮。它不是官方裸权重；`ckpt/adair5d.ckpt` 仅作固定验证参照。
四组都从同一载体、重新建立 AdamW 开始，整个原骨干及已训练的上下文路径解冻，
仅替换组保存的旧注意力副本冻结。

## 方法与消融

| 组 | 主路径算子 | 训练目标 |
| --- | --- | --- |
| `control` | 原 AdaIR 通道注意力 | L1 |
| `lg` | 局部 3×3 + 池化全局空间注意力，联合 softmax | L1 |
| `calibrated` | LG + 查询检索的局部／全局记忆校准 | L1 |
| `guided` | 上述机制 + 退化原型重建查询 | L1 + 弱类别匹配／使用均衡 |

`guided` 将每个位置的特征投影到冻结 CLIP 文本原型空间，得到 Noise、Rain、
Haze、Blur、Lowlight 的连续混合，再重建该位置的查询。它改变的是哪些局部／
全局位置参与值聚合；原型不是恢复专家，推理无需任务标签。校准使用独立的基础查询，
而非退化提示查询。局部和全局候选先共享 softmax，再校准、共同归一化。

原型来自 OpenAI ViT-B/32 的实际文本编码，随 checkpoint 保存；推理不加载 CLIP。
辅助监督只直接更新原型路由投影和温度，其梯度范数限制为新注意力重建梯度范数的
10% 以内。其余参数只接受恢复损失梯度；弱监督不是主恢复路径的替代目标。

这四组有机制和参数量差异，不能据此宣称参数量匹配的优越性。
`guided` 与 `calibrated` 的差异同时含查询机制与辅助监督；若有收益，仍应补
`guided` 去辅助损失对照。记录的关闭／打乱干预用于检查机制依赖，不能代替独立训练消融。

## 替换迁移

直接复制原注意力输出投影存在严重尺度不匹配：固定去雨验证裁块上，新响应 RMS
约为原响应的 61 倍，PSNR 从 37.0312 降至约 19.4449 dB。这是未训练的初始化诊断，
不是新方法的最终表现。

现在仅迁移点式 Q/K/V 投影，新输出投影零初始化。相同去雨裁块的纯替换初始
PSNR 为约 36.4341 dB。仍有约 0.60 dB 的替换损伤，不能认为初始化无损。
前 1536 次成功 Adam 更新（4 轮）进行
`(1-alpha) * frozen_old(x) + alpha * new(x)` 有限过渡；之后 alpha=1，
只执行新注意力。旧副本保存在 checkpoint 中便于恢复／干预，不参与纯替换推理。
过渡起点严格等于载体输出，过渡结束后的收益必须实际测量，不承诺追平或超过。

零输出头使 Q/K/V 第一更新的恢复梯度为零；输出头、校准强度、记忆参数依次开始学习。
预检使用三次临时 Adam 更新确认梯度传播，而不会把预期的首步零梯度判为失效。

## 离线运行

```bash
# GPU 空闲后执行：先短 GPU 预检和固定验证裁块初始化诊断，再依次训练四组
bash scripts/run_qurec_main.sh

# 仅打印命令
bash scripts/run_qurec_main.sh --dry-run

# 只检查 CUDA/BF16/显存/梯度，不正式训练
bash scripts/run_qurec_main.sh --preflight-only

# CPU 初始化诊断，不训练、不占 GPU
bash scripts/run_qurec_main.sh --phase diagnose --diagnose-device cpu

# 已训练组测试，保存图片；默认含完整 GoPro，可显式 --gopro-samples 100
bash scripts/evaluate_qurec_main.sh

# 仅测试一个组
bash scripts/evaluate_qurec_main.sh --arms guided
```

队列检测到已有项目训练／评估会报错退出，不终止别的任务。中断后重执行同一命令，
从最新完整原生 checkpoint 恢复权重、Adam、调度器、计数器和替换进度；不重置学习率。
不得改变同 tag 的签名配置；修改方案需新 `--tag`。

共同训练：40 轮、每轮 3072 次抽样（1536 microbatches / 384 更新）、patch192、
batch2、累积4、BF16；完整原骨干 LR=2e-6，旧频率／上下文 LR=5e-6，
新模块 LR=5e-5，恒定。保持原始任务抽样分布。不是完整数据集从零训练。

使用相同 570 个固定验证条件选权重；七种条件先将三种噪声汇总成一类，再计算五任务均值。
每轮保存指标，保留一个纯替换验证最优和 last，混合期不作为最终测试候选。
每 5 轮比较纯替换阶段最近两组完整 5 轮均值；不自动降 LR、停训或加入任务回退门槛。
测试按低光、去噪、去雨、去雾、去模糊顺序，逐图可续跑、每完成一类更新指标，保存 PNG。

结果：`experiment_results/qurec_main/qurec-main-v1/`；权重：
`experiment_checkpoints/qurec-main-v1-{arm}-40-seed20261013/`。

## 与参考实现的关系

参考用户提供的 `ACM_MM_2026-QuReC.pdf` 方法部分及本地 `~/project/QuReC`，
固定代码 commit `8498cfcf7140f6e345bbf064100a2540e9352c19`；源文件、SHA256
见 `third_party/qurec_reference/provenance.json`，原仓库未修改。

保留 DQRM 查询重建、联合局部／全局注意力与 LGRCM 校准公式；CPU 测试对照原
`DQRM_LGRCM` 的输出和全部参数梯度。当前迁移有明确差别：单个主路径注意力替换，
保留 AdaIR GDFN；全局池化上限 7×7；纯 PyTorch 局部算子；零输出头和有限迁移；
较弱且限制梯度的原型监督；不引入论文 FFT 损失。不是整篇 QuReC 的复现。

原仓库的重复 `QRCBlock` 定义及自定义 CUDA 接口不直接搬入；本地 GPU 正被其他
实验使用时仅完成 CPU 检查，不能据此宣称 192/BF16 的 GPU 显存和吞吐已验证。

判断依据：首先看迁移损伤能否追回、雨噪是否超同预算 control、雾／低光是否保持；
再检查关闭原型／校准、局部或全局通路是否造成一致退步，以及结构区域误差是否降低。
测试图 24/74 只作事后可视化，不参与训练和权重选择。
