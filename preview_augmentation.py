#!/usr/bin/env python
"""
preview_augmentation.py - SEE what each augmentation filter does before training with it.

Makes one picture (augmentation_preview.png):
    columns: original | each filter alone (forced on) | all filters (training probabilities)
    rows:    a few random training frames
    last row: real phone test images, to compare with what the filters produce

The question to ask: do the augmented training images look more like the
phone images? A filter that is much too strong (or not realistic) can make
the model worse.

Examples:
    python preview_augmentation.py
    python preview_augmentation.py --n 6 --scale 3 --seed 1
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from augmentation import FILTER_NAMES, N_FILTERS, get_train_transforms
from common import normalize, set_seed

HEADER = 18   # pixels of text above each column / row


def to_pil(img, scale):
    """float tensor [C, H, W] in [0, 1] -> PIL image, enlarged `scale` times."""
    arr = (img.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    im = Image.fromarray(arr)
    return im.resize((im.width * scale, im.height * scale), Image.Resampling.NEAREST)


def load_frame(x, i):
    """one uint8 (H, W, C) frame from the .npy -> float [C, H, W] in [0, 1]."""
    return normalize(torch.from_numpy(np.array(x[i])).permute(2, 0, 1))


def main():
    p = argparse.ArgumentParser(description="Save a picture showing every augmentation filter.")
    p.add_argument("--n", type=int, default=4, help="number of training frames (rows)")
    p.add_argument("--scale", type=int, default=2, help="enlarge the 128x128 images this many times")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="augmentation_preview.png")
    args = p.parse_args()
    set_seed(args.seed)

    columns = [("original", None)]
    for k, name in enumerate(FILTER_NAMES):
        mode = [0] * N_FILTERS
        mode[k] = 1
        columns.append((name, get_train_transforms(mode, always=True)))
    columns.append(("all (train p)", get_train_transforms([1] * N_FILTERS)))

    # mmap_mode="r": read only the frames we need, not the whole file
    x = np.load(Path(args.data_dir) / "X.npy", mmap_mode="r")
    rows = np.random.choice(len(x), size=min(args.n, len(x)), replace=False)
    test_path = Path(args.data_dir) / "X_test.npy"
    x_test = np.load(test_path, mmap_mode="r") if test_path.exists() else None

    size = x.shape[1] * args.scale                      # one cell is size x size
    n_rows = len(rows) + (1 if x_test is not None else 0)
    sheet = Image.new("RGB", (len(columns) * size, HEADER + n_rows * (size + HEADER)), "white")
    draw = ImageDraw.Draw(sheet)

    for c, (name, _) in enumerate(columns):
        draw.text((c * size + 4, 3), name, fill="black")

    for r, i in enumerate(rows):
        top = HEADER + r * (size + HEADER)
        draw.text((4, top + 3), f"training frame {i}", fill="black")
        original = load_frame(x, i)
        for c, (_, transform) in enumerate(columns):
            img = original if transform is None else transform(original.clone())
            sheet.paste(to_pil(img, args.scale), (c * size, top + HEADER))

    if x_test is not None:
        top = HEADER + len(rows) * (size + HEADER)
        draw.text((4, top + 3), "REAL phone test images (for comparison)", fill="black")
        picks = np.random.choice(len(x_test), size=min(len(columns), len(x_test)), replace=False)
        for c, i in enumerate(picks):
            sheet.paste(to_pil(load_frame(x_test, i), args.scale), (c * size, top + HEADER))

    sheet.save(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
