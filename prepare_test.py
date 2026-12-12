#!/usr/bin/env python
"""
prepare_test.py - Merge the hand-labelled phone test sets into .npy files.

Input (never modified):
    test_samples/
        set_a/
            data.csv        # 2 columns: image_name, steer  (steer is -1, 0 or 1)
            test_0000.jpg   # the header line "image_name,steer" is optional
            ...
        set_b/
            data.csv
            ...

    image_name is just the file name, looked up inside the same sub-folder
    (a path relative to the project root also works). JPG or PNG both work.

Output (in --output-dir, default ./data, next to X.npy / y.npy):
    X_test.npy            uint8   (N, H, W, 3)  resized images, channels-last, RGB
    y_test.npy            float32 (N, 1)        -1 = left, 0 = straight, 1 = right
    test_set_ids.npy      str     (N,)          sub-folder of each image
    test_image_names.npy  str     (N,)          file name of each image
    test_info.json        what was used to build these files

The images go through the SAME load_and_resize() as the training images
(imported from prepare.py), so both sets get exactly the same preprocessing.

Examples:
    python prepare_test.py                           # every sub-folder of ./test_samples
    python prepare_test.py test_samples/set_a        # only some sub-folders
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from prepare import load_and_resize, parse_size

VALID_LABELS = {-1.0, 0.0, 1.0} #left, straight, right


def parse_args():
    p = argparse.ArgumentParser(description="Merge test sub-folders into X_test.npy / y_test.npy.")
    p.add_argument("sample_dirs", nargs="*",
                   help="Test sub-folders to use. Default: every sub-folder of --samples-root "
                        "that contains a data.csv.")
    p.add_argument("--samples-root", default="test_samples")
    p.add_argument("--root", default=".", help="Project root (for image paths given from the root)")
    p.add_argument("--output-dir", default="data")
    p.add_argument("--size", type=parse_size, default=(128, 128),
                   help="Output image size WIDTHxHEIGHT, must match the training data (default: 128x128)")
    return p.parse_args()


def find_sample_dirs(args):
    if args.sample_dirs:
        dirs = [Path(d) for d in args.sample_dirs]
    else:
        root = Path(args.samples_root)
        if not root.is_dir():
            sys.exit(f"Test samples folder not found: {root.resolve()}")
        dirs = sorted(d for d in root.iterdir() if d.is_dir())
    dirs = [d for d in dirs if (d / "data.csv").is_file()]
    if not dirs:
        sys.exit("No test sub-folder with a data.csv was found.")
    return dirs


def resolve_image_path(raw_name, sample_dir, project_root):
    """Look in the sub-folder FIRST (the csv only has file names), then from the project root."""
    p = Path(raw_name.strip())
    for c in (sample_dir / p, sample_dir / p.name, p if p.is_absolute() else project_root / p):
        if c.is_file():
            return c
    return None


def read_rows(sample_dir):
    """Return a list of (image_name, label) from data.csv. A header line is skipped."""
    rows = []
    with open(sample_dir / "data.csv", newline="") as f:
        for line_no, row in enumerate(csv.reader(f), start=1):
            if not row or not row[0].strip():
                continue
            if len(row) < 2:
                print(f"  ! {sample_dir.name} line {line_no}: no label, skipped")
                continue
            try:
                label = float(row[1])
            except ValueError:
                if line_no == 1:
                    continue  # header such as "image_name,steer"
                print(f"  ! {sample_dir.name} line {line_no}: label '{row[1]}' is not a number, skipped")
                continue
            if label not in VALID_LABELS:
                print(f"  ! {sample_dir.name} line {line_no}: label {label} is not -1, 0 or 1, skipped")
                continue
            rows.append((row[0], label))
    return rows


def main():
    args = parse_args()
    width, height = args.size
    project_root = Path(args.root)
    out_dir = Path(args.output_dir)

    all_rows = []
    for d in find_sample_dirs(args):
        rows = read_rows(d)
        print(f"{d.name}: {len(rows)} rows")
        all_rows += [(d, name, label) for name, label in rows]

    n_max = len(all_rows)
    X = np.empty((n_max, height, width, 3), dtype=np.uint8)
    y = np.empty((n_max, 1), dtype=np.float32)
    set_ids, names, original_sizes = [], [], Counter()

    n = skipped = 0
    for d, raw_name, label in all_rows:
        img_path = resolve_image_path(raw_name, d, project_root)
        if img_path is None:
            print(f"  ! missing image, skipped: {d.name}/{raw_name}")
            skipped += 1
            continue
        try:
            with Image.open(img_path) as im:
                original_sizes[f"{im.width}x{im.height}"] += 1
            X[n] = load_and_resize(img_path, (width, height))
        except Exception as e:
            print(f"  ! unreadable image, skipped: {img_path} ({e})")
            skipped += 1
            continue
        y[n, 0] = label
        set_ids.append(d.name)
        names.append(Path(raw_name.strip()).name)
        n += 1

    if n == 0:
        sys.exit("No usable test image found, nothing saved.")

    X, y = X[:n], y[:n]
    set_ids, names = np.array(set_ids), np.array(names)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "X_test.npy", X)
    np.save(out_dir / "y_test.npy", y)
    np.save(out_dir / "test_set_ids.npy", set_ids)
    np.save(out_dir / "test_image_names.npy", names)

    labels = y[:, 0]
    info = {
        "image_size_wh": [width, height],
        "X_shape": list(X.shape),
        "X_dtype": "uint8 (0-255, not normalized)",
        "resize_method": "PIL BOX (area averaging), same as prepare.py",
        "original_image_sizes": dict(original_sizes),
        "labels": {"left (-1)": int((labels == -1).sum()), "straight (0)": int((labels == 0).sum()),
                   "right (1)": int((labels == 1).sum())},
        "frames_per_test_set": {s: int((set_ids == s).sum()) for s in sorted(set(set_ids.tolist()))},
        "frames_skipped": skipped,
    }
    with open(out_dir / "test_info.json", "w") as f:
        json.dump(info, f, indent=2)

    print(f"\nSaved {n} test images to {out_dir}/ ({skipped} skipped)")
    print(f"  X_test.npy {X.shape} uint8")
    print(f"  labels: {info['labels']}")
    print(f"  original image sizes: {info['original_image_sizes']}")
    print(f"  per test set: {info['frames_per_test_set']}")


if __name__ == "__main__":
    main()
