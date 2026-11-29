# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AdaIR is an all-in-one image restoration model (ICLR'25) that handles 5 degradation types: denoising (sigma 15/25/50), deraining, dehazing, deblurring, and low-light enhancement. The model uses a U-Net transformer architecture with frequency mining and modulation (FFT-based) to adaptively handle different degradations.

## Key Commands

```bash
# Train (default: all 5 degradation types)
python train.py

# Train on specific degradations
python train.py --de_type derain dehaze

# Test mode 6: all 5 degradations
python test.py --mode 6

# Test modes: 0=denoise, 1=derain, 2=dehaze, 3=deblur, 4=enhance, 5=three-task, 6=five-task
python test.py --mode 0
```

## Architecture

```
net/
  model.py          # AdaIR U-Net model: encoder (4-level), decoder (4-level), FreModule blocks
```

**Encoder**: Patch embedding → 4 levels of Transformer blocks with downsampling (PixelUnshuffle). Channel dims: 48 → 96 → 192 → 384.

**Decoder**: Upsampling (PixelShuffle) + skip connections + Transformer blocks. Three `FreModule` blocks are inserted at decoder levels 2-4 when `decoder=True`, performing frequency-domain feature modulation via FFT.

**FreModule** (`net/model.py:289-366`): Takes the input image and a feature map, applies FFT to decompose into low/high-frequency components using an adaptive threshold mask, then refines via channel cross-attention and a spatial/channel gating fusion (FreRefine).

**TransformerBlock**: Standard pre-norm design with MDTA (multi-head transposed self-attention) and GDFN (gated-Dconv feed-forward network).

### Data Flow (forward pass)

1. Input image → patch embedding → encoder_level1 → down1_2 → encoder_level2 → down2_3 → encoder_level3 → down3_4 → latent
2. latent → FreModule(inp_img, latent) → up4_3 → cat with encoder_level3 → decoder_level3 → FreModule(inp_img, dec3)
3. → up3_2 → cat with encoder_level2 → decoder_level2 → FreModule(inp_img, dec2)
4. → up2_1 → cat with encoder_level1 → decoder_level1 → refinement → output (+ global residual)

## Training Details

- **Framework**: PyTorch Lightning 2.0.1
- **Loss**: L1 loss
- **Optimizer**: AdamW (lr=2e-4)
- **Scheduler**: LinearWarmupCosineAnnealingLR (warmup=15 epochs, max=180 epochs)
- **Batch size**: 8 per GPU, patch size 128
- **Checkpoints**: Saved every epoch via ModelCheckpoint

## Dataset Structure

```
data/Train/
  Denoise/    # Clean images (BSD400, WED, Urban100) - synthetic Gaussian noise added online
  Derain/     # rainy/ and gt/ subdirectories (Rain100L)
  Dehaze/     # synthetic/ and original/ subdirectories (RESIDE)
  Deblur/     # blur/ and sharp/ subdirectories (GoPro)
  Enhance/    # low/ and gt/ subdirectories (LOL)
```

Data file lists are in `data_dir/` (`noisy/denoise.txt`, `rainy/rainTrain.txt`, `hazy/hazy_outside.txt`).

## Key Dependencies

- Python 3.8, PyTorch 1.13.1, CUDA 11.6
- lightning 2.0.1, torchvision, einops, wandb
- scikit-image, opencv-python, pillow, tqdm
