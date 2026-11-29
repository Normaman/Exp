# 已实现的核频率调制替换：结构图

- `01_network_u.png` / `.svg`：完整U形网络、各尺度/通道/块数、跳连、保留的Star和TKSA，以及唯一替换的fre3。
- `02_fre3_detail_and_control.png` / `.svg`：新fre3的真实条件路径、待聚合特征路径、核FFT、局部应用、末端CA与缩放接口，以及dynamic匹配对照。
- `draw.py`：可再生成的Matplotlib代码原生绘图；不是AI生成图片，不代表效果实验。

```bash
/home/ecust/miniconda3/envs/dl/bin/python research/figures/adaptive_kernel_replacement/draw.py
```

对应代码：`experiments/adaptive_kernel/operators.py`、`model.py`。说明：`research/adaptive_kernel_replacement.md`。

注意：保留的Fre1/Fre2仍进行输入软分频；新增核也使用两个固定互补频谱组，但调节对象是逐位置生成的卷积核。不能将此版称为整个网络不分频、逐像素退化分类或官方AdaptIR复现。
