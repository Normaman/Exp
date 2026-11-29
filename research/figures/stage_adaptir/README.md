# 当前阶段式恢复网络流程图

依据实际 `experiments/stage_adaptir/model.py`、`operators.py` 绘制，不是之前单尺度fre3或瓶颈插入实验的图。

- `01_network_u.png/.svg`：完整U型网络、通道/分辨率/块数量、三条跳连、RGB引导与图像残差、三个条件传递。
- `02_fre_detail.png/.svg`：软频带保留，原两路引导CA保留；原FreRefine和末端CA移除；一套核恢复及双输出。
- `03_decoder_and_kernel.png/.svg`：新解码块的实际V/条件来源、两个残差、RFEM、核FFT及两组实验的区别。

保留模块不代表冻结参数；正式训练全部有效参数解冻。完整方法和离线训练指令见 `research/stage_adaptir_reconstruction.md`。

在项目根目录生成：

```bash
/home/ecust/miniconda3/envs/dl/bin/python -m research.figures.stage_adaptir.draw
```

图形是可编辑矢量资产，PNG为其导出。生成过程只绘图，不加载数据、不执行网络推理、不启动拟合或训练。
