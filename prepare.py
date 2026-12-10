#!/usr/bin/env python
"""
prepare.py - Merge TensorKart-style recordings into .npy files for training.

Input (never modified):
    samples/
        luigi_raceway/
            data.csv        # one row per frame: image_path, y0, y1, y2, y3, y4
            img_0.png
            ...
        mario_raceway/
            data.csv
            ...

    image_path is relative to the project root (e.g. samples/luigi_raceway/img_0.png).
    The 5 y values are: joystick x, joystick y, button A, button B, button RB.

Output (in --output-dir, default ./data):
    X.npy          uint8   (N, H, W, 3)  resized images, channels-last
    y.npy          float32 (N, K)        only the y columns selected by --y-mask
    track_ids.npy  str     (N,)          name of the sample folder of each frame
    info.json      what was used to build these files (size, mask, tracks, counts)

Frames are kept IN ORDER (no shuffling), so the time order and the track of
each frame are preserved for splitting and for later work.

Examples:
    python prepare.py                                  # all subfolders of ./samples
    python prepare.py --y-mask 1 0 0 0 0               # steering only (default)
    python prepare.py --size 200x66 --output-dir data_200x66
    python prepare.py samples/luigi_raceway samples/mario_raceway
    python prepare.py --corrections-file corrections_kept.txt   # only the listed correction runs

--corrections-file: a text file with the names of the correction folders to
keep (one per line, or separated by spaces). The other "correction*" folders
are left out; the full runs (desert1, luigi2, ...) are not affected. The
folders stay on disk, nothing is deleted.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

Y_NAMES = ["joystick_x", "joystick_y", "button_a", "button_b", "button_rb"]
CORRECTION_PREFIX = "correction"   # same as SHORT_RUN_PREFIX in common.py


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_size(text):
    """'128x128' -> (128, 128) as (width, height)."""
    try:
        w, h = text.lower().split("x")
        w, h = int(w), int(h)
    except ValueError:
        raise argparse.ArgumentTypeError(f"size must look like 200x66, got '{text}'")
    if w < 61 or h < 61:
        # Below 61 px the 5 conv layers of PilotNet shrink the image to nothing.
        raise argparse.ArgumentTypeError("width and height must be at least 61 for PilotNet")
    return w, h


def parse_args():
    p = argparse.ArgumentParser(description="Merge sample folders into X.npy / y.npy.")
    p.add_argument("sample_dirs", nargs="*",
                   help="Sample folders to use. Default: every subfolder of --samples-root "
                        "that contains a data.csv.")
    p.add_argument("--samples-root", default="samples",
                   help="Folder containing one subfolder per recording (default: samples)")
    p.add_argument("--root", default=".",
                   help="Project root the image paths in data.csv are relative to (default: .)")
    p.add_argument("--output-dir", default="data", help="Where to save the .npy files (default: data)")
    p.add_argument("--size", type=parse_size, default=(128, 128),
                   help="Output image size WIDTHxHEIGHT (default: 128x128, what the model expects)")
    p.add_argument("--corrections-file", default=None,
                   help="text file listing the correction folders to keep (default: keep all)")
    p.add_argument("--y-mask", type=int, nargs=5, default=[1, 0, 0, 0, 0],
                   metavar=("X", "Y", "A", "B", "RB"),
                   help="Which of the 5 y columns to keep, 1 = keep, 0 = drop "
                        "(default: 1 0 0 0 0 = steering only)")
    args = p.parse_args()

    if any(v not in (0, 1) for v in args.y_mask):
        p.error("--y-mask values must be 0 or 1")
    if sum(args.y_mask) == 0:
        p.error("--y-mask must keep at least one column")
    return args


# ---------------------------------------------------------------------------
# Reading the CSVs
# ---------------------------------------------------------------------------

def find_sample_dirs(args):
    if args.sample_dirs:
        dirs = [Path(d) for d in args.sample_dirs]
    else:
        root = Path(args.samples_root)
        if not root.is_dir():
            sys.exit(f"Samples folder not found: {root.resolve()}")
        # sorted() so the order (and so X.npy) is the same on every computer
        dirs = sorted(d for d in root.iterdir() if d.is_dir())

    dirs = [d for d in dirs if (d / "data.csv").is_file()]

    if args.corrections_file:
        keep = set(Path(args.corrections_file).read_text().split())
        found = {d.name for d in dirs}
        missing = sorted(keep - found)
        if missing:
            print(f"  ! listed in {args.corrections_file} but not found: {missing}")
        dropped = [d.name for d in dirs if d.name.startswith(CORRECTION_PREFIX) and d.name not in keep]
        dirs = [d for d in dirs if not d.name.startswith(CORRECTION_PREFIX) or d.name in keep]
        print(f"corrections: {sum(d.name.startswith(CORRECTION_PREFIX) for d in dirs)} kept, "
              f"{len(dropped)} left out")

    if not dirs:
        sys.exit("No sample folder with a data.csv was found.")
    return dirs


def resolve_image_path(raw_path, sample_dir, project_root):
    """Find the image file. data.csv paths should be relative to the project
    root, but we also accept absolute paths, or paths relative to the sample
    folder, so recordings made on another computer still work."""
    p = Path(raw_path.strip())
    candidates = [
        p if p.is_absolute() else project_root / p,   # relative to project root (expected)
        sample_dir / p,                              # relative to the sample folder
        sample_dir / p.name,                         # just the file name, in the sample folder
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def read_rows(sample_dir):
    """Return a list of (image_path_string, [5 floats]) from data.csv.
    A header line, if present, is skipped automatically."""
    rows = []
    with open(sample_dir / "data.csv", newline="") as f:
        for line_no, row in enumerate(csv.reader(f), start=1):
            if not row or not row[0].strip():
                continue
            try:
                y = [float(v) for v in row[1:6]]
            except ValueError:
                if line_no == 1:
                    continue  # header line such as "path,x,y,a,b,rb"
                print(f"  ! {sample_dir.name} line {line_no}: y values are not numbers, skipped")
                continue
            if len(y) != 5:
                print(f"  ! {sample_dir.name} line {line_no}: expected 5 y values, got {len(y)}, skipped")
                continue
            rows.append((row[0], y))
    return rows


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def load_and_resize(path, size):
    """Open an image, force RGB, resize to size=(width, height).
    BOX resampling averages all source pixels covered by each output pixel
    (the 'area' method), which is the right choice when shrinking a lot.
    IMPORTANT: the phone app must use exactly the same resize."""
    with Image.open(path) as img:
        img = img.convert("RGB")
        img = img.resize(size, resample=Image.Resampling.BOX)
        return np.asarray(img, dtype=np.uint8)   # shape (height, width, 3)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    width, height = args.size
    project_root = Path(args.root)
    out_dir = Path(args.output_dir)
    keep_cols = [i for i, v in enumerate(args.y_mask) if v == 1]

    sample_dirs = find_sample_dirs(args)

    # 1) Read every CSV first, so we know the total number of frames and can
    #    allocate X once (much faster and lighter than growing a Python list
    #    of images and stacking it at the end).
    all_rows = []                      # (sample_dir, raw_path, y)
    for d in sample_dirs:
        rows = read_rows(d)
        print(f"{d.name}: {len(rows)} rows")
        all_rows += [(d, path, y) for path, y in rows]

    n_max = len(all_rows)
    X = np.empty((n_max, height, width, 3), dtype=np.uint8)
    y = np.empty((n_max, len(keep_cols)), dtype=np.float32)
    track_ids = []

    # 2) Load and resize every image, in order.
    n = 0
    skipped = 0
    for i, (d, raw_path, y_full) in enumerate(all_rows):
        img_path = resolve_image_path(raw_path, d, project_root)
        if img_path is None:
            print(f"  ! missing image, skipped: {raw_path}")
            skipped += 1
            continue
        try:
            X[n] = load_and_resize(img_path, (width, height))
        except Exception as e:   # corrupted / unreadable screenshot
            print(f"  ! unreadable image, skipped: {img_path} ({e})")
            skipped += 1
            continue
        y[n] = [y_full[c] for c in keep_cols]
        track_ids.append(d.name)
        n += 1

        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{n_max} images processed")

    # Drop the empty slots left by skipped frames.
    X, y = X[:n], y[:n]
    track_ids = np.array(track_ids)

    if n == 0:
        sys.exit("No usable frame found, nothing saved.")

    # 3) Save.
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "X.npy", X)
    np.save(out_dir / "y.npy", y)
    np.save(out_dir / "track_ids.npy", track_ids)

    info = {
        "image_size_wh": [width, height],
        "X_shape": list(X.shape),
        "X_dtype": "uint8 (0-255, not normalized)",
        "resize_method": "PIL BOX (area averaging)",
        "y_mask": args.y_mask,
        "corrections_file": args.corrections_file,
        "y_columns": [Y_NAMES[c] for c in keep_cols],
        "y_shape": list(y.shape),
        "frames_per_track": {str(t): int((track_ids == t).sum()) for t in sorted(set(track_ids))},
        "frames_skipped": skipped,
        "shuffled": False,
    }
    with open(out_dir / "info.json", "w") as f:
        json.dump(info, f, indent=2)

    print(f"\nSaved {n} frames to {out_dir}/ ({skipped} skipped)")
    print(f"  X.npy {X.shape} uint8, {X.nbytes / 1e6:.1f} MB")
    print(f"  y.npy {y.shape} -> columns {info['y_columns']}")
    print(f"  track_ids.npy -> {info['frames_per_track']}")


if __name__ == "__main__":
    main()