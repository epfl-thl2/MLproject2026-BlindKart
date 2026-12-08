#!/usr/bin/env python
"""
grid_search.py - train one model per combination of hyperparameters.

Every run goes to models/<name>/ (model.pt + history.json), e.g.
models/bs32_do0.1_lr0.001_s0/. A run that already finished is skipped, so you
can stop the script and start it again later. models/grid_summary.csv lists
all finished runs, best validation loss first.

Examples:
    python grid_search.py                                     # 4 x 5 = 20 runs
    python grid_search.py --arch mobilenet_v3_small --batch-sizes 32 64 --dropouts 0 0.1 0.2 --lrs 1e-3 3e-4
    python grid_search.py --archs pilotnet mobilenet_v3_small --batch-sizes 64 --dropouts 0.1 --seeds 0 1
    python grid_search.py --seeds 0 1 2 --batch-sizes 64 --dropouts 0.1   # check the noise

    # augmentation study: best settings, no filter / each filter alone / all, 2 seeds
    python grid_search.py --batch-sizes 64 --dropouts 0.1 --seeds 0 1 --da 00000 10000 01000 00100 00010 00001 11111

--da takes one 5-digit code per setting: gaussian, glare, distortion, color, motion.
"""

import argparse
import csv
import itertools
import json
from pathlib import Path
import torch

from common import get_device, load_train_data, split_train_val, smooth_labels
from train_model import DEFAULTS, run_name, train_one


def parse_da(text):
    """'00100' -> [0, 0, 1, 0, 0]"""
    if len(text) != 5 or any(c not in "01" for c in text):
        raise argparse.ArgumentTypeError(f"--da codes must be 5 digits 0/1 like 00100, got '{text}'")
    return [int(c) for c in text]


def parse_args():
    p = argparse.ArgumentParser(description="Grid search over batch size / dropout / lr.")
    p.add_argument(
        "--arch",
        "--archs",
        dest="archs",
        type=str,
        nargs="+",
        default=[DEFAULTS["arch"]],
        help="Model architecture(s) to train, e.g. pilotnet mobilenet_v3_small",
    )
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[16, 32, 64, 128])
    p.add_argument("--dropouts", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.15, 0.2])
    p.add_argument("--lrs", type=float, nargs="+", default=[DEFAULTS["lr"]])
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--da", type=parse_da, nargs="+", default=[[0, 0, 0, 0, 0]],
                   help="augmentation codes, e.g. --da 00000 00100 11111")
    p.add_argument("--num-workers", type=int, default=DEFAULTS["num_workers"])
    p.add_argument("--max-epochs", type=int, default=DEFAULTS["max_epochs"])
    p.add_argument("--patience", type=int, default=DEFAULTS["patience"])
    p.add_argument("--val-frac", type=float, default=DEFAULTS["val_frac"])
    p.add_argument("--threshold", type=float, default=DEFAULTS["threshold"])
    p.add_argument("--loss", choices=["euclidean", "L2"], default=DEFAULTS["loss"])
    p.add_argument("--data-dir", default="data")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--overwrite", action="store_true", help="re-train runs that already finished")
    p.add_argument("--smooth-window", type=int, default=DEFAULTS["smooth_window"])
    return p.parse_args()


def is_finished(run_dir):
    h = run_dir / "history.json"
    if not (h.exists() and (run_dir / "model.pt").exists()):
        return False
    try:
        return json.loads(h.read_text(encoding="utf-8")).get("finished", False)
    except json.JSONDecodeError:
        return False


def write_summary(models_dir):
    rows = []
    for h in sorted(models_dir.glob("*/history.json")):
        s = json.loads(h.read_text(encoding="utf-8"))
        c = s["config"]
        rows.append({
            "name": s["name"], "arch": c.get("arch", "pilotnet"), "batch_size": c["batch_size"], "dropout": c["dropout"],
            "lr": c["lr"], "da": "".join(str(v) for v in c.get("da", [0] * 5)),
            "seed": c["seed"], "best_epoch": s["best_epoch"],
            "epochs_run": s["epochs_run"], "best_val_loss": round(s["best_val_loss"], 5),
            "train_seconds": s["train_seconds"],
        })
    rows.sort(key=lambda r: r["best_val_loss"])
    if rows:
        with open(models_dir / "grid_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


def main():
    args = parse_args()
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print("device:", device)

    # Load the data and make the split ONCE: every run sees exactly the same frames.
    x, y, track_ids = load_train_data(args.data_dir)
    if args.smooth_window > 1:
        y = torch.from_numpy(smooth_labels(y.numpy(), track_ids, args.smooth_window))
    train_idx, val_idx = split_train_val(track_ids, len(x), args.val_frac)
    print(f"{len(x)} frames: {len(train_idx)} train, {len(val_idx)} val")

    grid = list(
        itertools.product(args.archs, args.batch_sizes, args.dropouts, args.lrs, args.da, args.seeds)
    )
    print(f"{len(grid)} runs in the grid")

    for k, (arch, bs, do, lr, da, seed) in enumerate(grid, start=1):
        cfg = dict(DEFAULTS, arch=arch, batch_size=bs, dropout=do, lr=lr, da=da, seed=seed,
                   num_workers=args.num_workers,
                   max_epochs=args.max_epochs, patience=args.patience,
                   val_frac=args.val_frac, threshold=args.threshold, loss=args.loss, smooth_window=args.smooth_window)
        run_dir = models_dir / run_name(cfg)
        if is_finished(run_dir) and not args.overwrite:
            print(f"[{k}/{len(grid)}] {run_dir.name}: already done, skipped")
            continue
        print(f"\n[{k}/{len(grid)}] {run_dir.name}")
        train_one(cfg, x, y, train_idx, val_idx, device, run_dir)
        write_summary(models_dir)          # updated after every run

    rows = write_summary(models_dir)
    print(f"\nAll runs (best val loss first), saved to {models_dir / 'grid_summary.csv'}:")
    print(f"{'name':<36} {'arch':<18} {'best_epoch':>10} {'val_loss':>9} {'time_s':>8}")
    for r in rows:
        print(f"{r['name']:<36} {r['arch']:<18} {r['best_epoch']:>10} {r['best_val_loss']:>9.4f} {r['train_seconds']:>8}")


if __name__ == "__main__":
    main()
