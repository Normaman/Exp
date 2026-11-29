"""
AdaIR inference — restore degraded images from a directory.

Usage:
    python infer.py -i ./test_images -o ./results
    python infer.py -i data/test/derain/Rain100L/input -o ./results -c ckpt/adair5d.ckpt
    python infer.py -i /home/ecust/project/data/SDDSPR_val/dark -o ./results
    python infer.py -i /path/to/folder -o /path/to/output -o ./results
"""

import os
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch

from net.model_original import AdaIR


def crop_img(image, base=16):
    """Crop spatial dims to multiple of base (center-crop)"""
    h, w = image.shape[:2]
    crop_h = h % base
    crop_w = w % base
    return image[crop_h // 2:h - crop_h + crop_h // 2, crop_w // 2:w - crop_w + crop_w // 2]


IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


@torch.no_grad()
def infer(args):
    torch.cuda.set_device(args.cuda)
    device = torch.device('cuda')

    # ── Load model ──────────────────────────────────────────────
    print(f"[1/3] Loading checkpoint: {args.ckpt}")
    state = torch.load(args.ckpt, map_location='cpu')

    model = AdaIR(decoder=True).to(device)
    model.eval()

    # Handle Lightning checkpoint (contains 'state_dict') vs plain state_dict
    if 'state_dict' in state:
        sd = {}
        for k, v in state['state_dict'].items():
            if k.startswith('net.'):
                sd[k[4:]] = v          # remove 'net.' prefix
            elif k.startswith('_') or k.startswith('loss_fn'):
                continue               # skip internal / loss keys
            else:
                sd[k] = v
        missing, unexpected = model.load_state_dict(sd, strict=False)
    else:
        # Try loading as plain state_dict; if it has unexpected keys,
        # fall back to stripping any known prefixes.
        try:
            missing, unexpected = model.load_state_dict(state, strict=True)
        except RuntimeError:
            sd = {}
            for k, v in state.items():
                if k.startswith('net.'):
                    sd[k[4:]] = v
                elif k.startswith('_') or k.startswith('loss_fn'):
                    continue
                else:
                    sd[k] = v
            missing, unexpected = model.load_state_dict(sd, strict=False)

    if missing:
        print(f"  Missing keys (ignored): {len(missing)}")
    if unexpected:
        print(f"  Unexpected keys (ignored): {len(unexpected)}")
    print("  ✓ Model loaded")

    # ── Collect input files ─────────────────────────────────────
    output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)

    if os.path.isfile(args.input):
        files = [args.input]
    else:
        files = sorted([
            os.path.join(args.input, f) for f in os.listdir(args.input)
            if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
        ])

    if not files:
        print(f"✗ No image files found in {args.input}")
        return

    print(f"[2/3] Processing {len(files)} images on GPU {args.cuda} …")

    # ── Run inference ───────────────────────────────────────────
    for fpath in tqdm(files, desc="Inferring"):
        # Load → numpy [0, 1]
        img = Image.open(fpath).convert('RGB')
        img_np = np.array(img).astype(np.float32) / 255.0
        img_np = crop_img(img_np, base=16)

        # (H,W,C) → (1,C,H,W)
        tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(device)

        output = model(tensor)

        # (1,C,H,W) → (H,W,C) → uint8 [0, 255]
        out_np = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
        out_np = np.clip(out_np * 255, 0, 255).astype(np.uint8)

        out_name = os.path.splitext(os.path.basename(fpath))[0]
        out_path = os.path.join(output_dir, f"{out_name}.png")
        Image.fromarray(out_np).save(out_path)

    print(f"[3/3] Done → {output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="AdaIR inference — restore all images in a folder")
    parser.add_argument('-i', '--input',  type=str, required=True,
                        help='Input image or directory of images')
    parser.add_argument('-o', '--output', type=str, default='./output',
                        help='Output directory (default: ./output)')
    parser.add_argument('-c', '--ckpt',   type=str, default='ckpt/adair5d.ckpt',
                        help='Checkpoint path (default: ckpt/adair5d.ckpt)')
    parser.add_argument('--cuda', type=int, default=0,
                        help='GPU device ID (default: 0)')
    args = parser.parse_args()
    infer(args)
