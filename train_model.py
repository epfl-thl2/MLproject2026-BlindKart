#!/usr/bin/env python
"""
train_model.py - train ONE steering model on data/X.npy, data/y.npy.

Architectures (--arch): pilotnet, mobilenet_v3_small, mobilenet_gru.
mobilenet_gru reads --seq-len consecutive frames and predicts the steering of the last one.

Output (in models/<name>/):
    model.pt       best checkpoint (lowest validation loss): weights + config
    history.json   config, loss of every epoch, best epoch, training time

Epochs: training stops when the validation loss has not improved for
--patience epochs (early stopping), or at --max-epochs. The saved model is
the one from the best epoch, not the last one.

Examples:
    python train_model.py                                   # defaults
    python train_model.py --batch-size 64 --dropout 0.1
    python train_model.py --max-epochs 100 --patience 10 --name long_run
    python train_model.py --da 0 0 1 0 0                    # with the distortion filter
    python train_model.py --da 1 1 1 1 1 --num-workers 4    # the 5 first filters, 4 loading processes
    python train_model.py --da 0 0 0 0 0 1 1                # hide the kart + the borders
    python train_model.py --arch mobilenet_gru --seq-len 8 --lr 3e-4

Data augmentation (--da) is applied to the TRAINING images only, a new random
version of each image at every epoch. Validation images are never augmented.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import DataLoader

from augmentation import (N_FILTERS, AugmentedTensorDataset, SequenceAugmentedDataset,
                          full_mode, get_train_transforms)
from common import (SEQUENCE_ARCHS, Sample, class_distribution, create_model, customized_loss,
                    get_device, load_train_data, save_checkpoint, sequence_windows, set_seed,
                    split_train_val, to_model_input, smooth_labels)

DEFAULTS = {
    "arch": "pilotnet",
    "seq_len": 8,          # number of consecutive frames for MobileNet+GRU
    "batch_size": 32,
    "dropout": 0.2,
    "lr": 1e-3,
    "max_epochs": 50,
    "patience": 8,
    "min_delta": 1e-4,     # an improvement smaller than this does not count
    "val_frac": 0.1,
    "threshold": 0.2,      # |steer| <= threshold -> "straight" (used for class weights)
    "loss": "euclidean",
    "seed": 0,
    "da": [0] * N_FILTERS,  # augmentation flags: gaussian, glare, distortion, color, motion, car, border
    "num_workers": 0,      # processes preparing batches in parallel (0 = main process)
    "smooth_window": 1,    # frames in the label moving average (1 = no smoothing)
}



GRU_ARCHS = SEQUENCE_ARCHS
def run_name(cfg):
    """Automatically generate a unique folder name from the run hyperparameters.

    Args:
        cfg (dict): Configuration dictionary containing at least the keys
            ``batch_size``, ``dropout``, ``lr``, ``da``, and ``seed`` (as well as
            ``arch`` and ``seq_len`` optionally).

    Returns:
        str: Formatted run identifier, for example:
            ``"pilotnet_bs32_do0.2_lr0.001_da0000000_s0"`` or
            ``"mobilenet_gru_seq8_bs32_do0.2_lr0.0003_da1111100_s0"``.
    """
    arch = cfg.get("arch", DEFAULTS["arch"])
    da = "".join(str(v) for v in cfg["da"])
    seq_tag = f"_seq{cfg.get('seq_len', DEFAULTS['seq_len'])}" if arch.lower() in GRU_ARCHS else ""
    return f"{arch}{seq_tag}_bs{cfg['batch_size']}_do{cfg['dropout']:g}_lr{cfg['lr']:g}_da{da}_s{cfg['seed']}"


# **** In this function normalization is done before evaluating model, it should be used on unnormalized data only!!!  *******
# **** this function is not used in the training however, and shouldnt be!
@torch.no_grad()
def mean_loss(model, x, y, idx, cfg, dist, device, batch_size=256):
    """Evaluate the average validation loss of a single-frame model (without augmentation).

    Note:
        This function expects **unnormalized** images (``uint8`` in ``[0, 255]``)
        and delegates ``[0, 1]`` normalization to ``to_model_input``. It must
        never be called on already normalized tensors (such as those yielded by
        ``AugmentedTensorDataset``).

    Args:
        model (torch.nn.Module): Single-frame prediction model (e.g., PilotNet,
            MobileNetV3). Automatically switched to ``eval()`` mode.
        x (torch.Tensor): Full tensor of raw images with shape ``(N, C, H, W)``
            and dtype ``uint8``.
        y (torch.Tensor): Full tensor of steering labels with shape ``(N, 1)``
            and dtype ``float32``.
        idx (torch.Tensor): 1D tensor of frame indices to evaluate (typically
            ``val_idx_t``).
        cfg (dict): Run configuration containing the keys ``"loss"``
            (``"euclidean"`` or ``"L2"``) and ``"threshold"`` (straight-line cutoff).
        dist (list[float]): Proportions of the 3 classes ``[left, straight, right]``
            computed on the training split to weight the loss.
        device (torch.device): Target compute device (``cuda``, ``mps``, or ``cpu``).
        batch_size (int, optional): Batch size used during validation inference.
            Defaults to ``256``.

    Returns:
        float: Class-weighted mean loss over all frames specified by ``idx``.
    """
    model.eval()
    total = 0.0
    for i in range(0, len(idx), batch_size):
        b = idx[i:i + batch_size]
        preds = model(to_model_input(x[b], device)) # to model inputs handles the normalization to [0,1]
        loss = customized_loss(y[b].to(device), preds, cfg["loss"], cfg["threshold"], dist)
        total += loss.item() * len(b)
    return total / len(idx)


def train_one(cfg, x, y, train_idx, val_idx, device, out_dir):
    """
    Train one model with config `cfg`. x: uint8 (N,C,H,W) tensor, y: float (N,1) tensor.
    Applies data augmentation exclusively on ``train_idx`` at each epoch,
    evaluates on ``val_idx`` without augmentation, saves the best epoch weights
    to ``out_dir/model.pt``, and writes the full training log to
    ``out_dir/history.json``.

    Args:
        cfg (dict): Hyperparameter dictionary (``arch``, ``batch_size``,
            ``dropout``, ``lr``, ``max_epochs``, ``patience``, ``min_delta``,
            ``threshold``, ``loss``, ``seed``, ``da``, ``num_workers``).
        x (torch.Tensor): Raw images with shape ``(N, C, H, W)`` as ``uint8``.
        y (torch.Tensor): Target steering values with shape ``(N, 1)`` as ``float32``.
        train_idx (np.ndarray): 1D array of frame indices reserved for training.
        val_idx (np.ndarray): 1D array of frame indices reserved for validation.
        device (torch.device): Target compute device for training (GPU/MPS/CPU).
        out_dir (str | Path): Output directory where ``model.pt`` and
            ``history.json`` will be saved.

    Raises:
        ValueError: If ``val_idx`` is empty (e.g., ``--val-frac`` is too small).

    Returns:
        dict: Training summary containing:
            - ``"name"`` (str): Name of the output folder.
            - ``"config"`` (dict): Full configuration enriched with dataset metadata.
            - ``"best_epoch"`` (int): Epoch number that achieved the lowest validation loss.
            - ``"best_val_loss"`` (float): Lowest validation loss reached.
            - ``"epochs_run"`` (int): Total number of epochs executed before stopping.
            - ``"train_seconds"`` (float): Total training duration in seconds.
            - ``"history"`` (list[dict]): Per-epoch train and validation loss records.
            - ``"finished"`` (bool): ``True`` once training completes cleanly.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])

    # class shares (left, straight, right) of THIS training split, for the loss weights
    if len(val_idx) == 0:
        raise ValueError("Empty validation set: increase --val-frac")
    dist = [float(d) for d in class_distribution(y.numpy()[train_idx], cfg["threshold"])]

    arch = cfg.get("arch", DEFAULTS["arch"])
    cfg = dict(cfg, arch=arch, class_distribution=dist, img_size_wh=[Sample.IMG_W, Sample.IMG_H],
                normalization="uint8 / 255 -> [0, 1]", n_train=int(len(train_idx)),
                n_val=int(len(val_idx)))


    model = create_model(arch=cfg["arch"], dropout=cfg["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    train_idx_t = torch.from_numpy(np.asarray(train_idx, dtype=np.int64))
    val_idx_t = torch.from_numpy(np.asarray(val_idx, dtype=np.int64))

    # Training images go through the augmentation filters (None = no filter).
    # The dataset returns float images already in [0, 1].
    transform = get_train_transforms(mode=cfg["da"])
    train_dataset = AugmentedTensorDataset(x, y, transform=transform, indices=train_idx_t)
    workers = cfg["num_workers"]
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,                          # new order at every epoch
        num_workers=workers,
        pin_memory=(device.type == "cuda"),    # faster copy to the GPU
        persistent_workers=workers > 0,        # keep the worker processes between epochs
    )

    best_val, best_epoch, bad_epochs, history = float("inf"), 0, 0, []
    t0 = time.time()
    print(f"\n=== {out_dir.name}: arch={cfg['arch']}, {len(train_idx)} train / {len(val_idx)} val frames, "
          f"class shares L/S/R = {dist[0]:.2f}/{dist[1]:.2f}/{dist[2]:.2f}, "
          f"augmentation {cfg['da']}")

    for epoch in range(1, cfg["max_epochs"] + 1):
        # Training phase (dropout active)
        model.train()
        total = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device, non_blocking=True)   # already normalized: no /255 here
            batch_y = batch_y.to(device, non_blocking=True)

            optimizer.zero_grad()
            preds = model(batch_x)
            loss = customized_loss(batch_y, preds, cfg["loss"], cfg["threshold"], dist)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch_x)
        train_loss = total / len(train_dataset)

        # Validation phase (dropout off)
        val_loss = mean_loss(model, x, y, val_idx_t, cfg, dist, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        msg = f"Epoch {epoch}/{cfg['max_epochs']} - loss: {train_loss:.4f} - val_loss: {val_loss:.4f}"
        if val_loss < best_val - cfg["min_delta"]:
            best_val, best_epoch, bad_epochs = val_loss, epoch, 0
            save_checkpoint(out_dir / "model.pt", model, cfg,
                            best_epoch=best_epoch, best_val_loss=best_val)
            msg += "  (best, saved)"
        else:
            bad_epochs += 1
        print(msg)

        if bad_epochs >= cfg["patience"]:
            print(f"Early stopping: no improvement for {cfg['patience']} epochs.")
            break

    summary = {
        "name": out_dir.name,
        "config": cfg,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "epochs_run": len(history),
        "train_seconds": round(time.time() - t0, 1),
        "history": history,
        "finished": True,
    }
    (out_dir / "history.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Best epoch {best_epoch}, val_loss {best_val:.4f} -> {out_dir / 'model.pt'}")
    return summary


def parse_args():
    p = argparse.ArgumentParser(description="Train one steering model.")
    p.add_argument("--seq-len", type=int, default=DEFAULTS["seq_len"],
                   help="number of consecutive frames per sequence for MobileNet+GRU")
    p.add_argument("--arch", type=str, default=DEFAULTS["arch"],
                    help="Model architecture (e.g. pilotnet, mobilenet_v3_small)")
    p.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    p.add_argument("--dropout", type=float, default=DEFAULTS["dropout"])
    p.add_argument("--lr", type=float, default=DEFAULTS["lr"], help="Adam learning rate")
    p.add_argument("--max-epochs", type=int, default=DEFAULTS["max_epochs"])
    p.add_argument("--patience", type=int, default=DEFAULTS["patience"],
                   help="stop after this many epochs without val improvement")
    p.add_argument("--val-frac", type=float, default=DEFAULTS["val_frac"],
                   help="share of each track (its last frames) used for validation")
    p.add_argument("--threshold", type=float, default=DEFAULTS["threshold"])
    p.add_argument("--loss", choices=["euclidean", "L2"], default=DEFAULTS["loss"])
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    p.add_argument("--da", type=int, nargs="+", default=DEFAULTS["da"],
                   help="augmentation flags: gaussian glare distortion color motion car border, "
                        "e.g. --da 0 0 1 0 0 0 0 (distortion only). 5 flags = car and border off")
    p.add_argument("--num-workers", type=int, default=DEFAULTS["num_workers"],
                   help="processes preparing augmented batches (try 2-4 if training is slow)")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--name", default=None, help="folder name in --models-dir (default: from the params)")
    p.add_argument("--smooth-window", type=int, default=DEFAULTS["smooth_window"],
                   help="moving average of the steering over N frames (odd number, 1 = off)")
    return p.parse_args()


@torch.no_grad()
def mean_loss_gru(model, x, y, windows, cfg, dist, device, batch_size=64):
    """"
    Validation loss of a GRU model. windows: (M, T) frame indices (sequence_windows).
    Args:
        model (torch.nn.Module): Sequential steering model (e.g.,
            ``MobileNetV3GRUSteering``).
        x (torch.Tensor): Raw images with shape ``(N, C, H, W)`` as ``uint8``.
        y (torch.Tensor): Steering labels with shape ``(N, 1)`` as ``float32``.
        windows (np.ndarray): 2D integer index array of shape ``(M, T)``, where
            ``M`` is the number of sequences and ``T = seq_len``.
        cfg (dict): Run configuration containing ``"loss"`` and ``"threshold"``.
        dist (list[float]): Class proportions ``[left, straight, right]`` from
            the training split.
        device (torch.device): Target compute device (GPU/MPS/CPU).
        batch_size (int, optional): Number of sequences evaluated simultaneously.
            Defaults to ``64`` (smaller than ``mean_loss`` because each sequence
            contains ``T`` frames).

    Returns:
        float: Class-weighted mean loss across all ``M`` validation windows.
    """
    model.eval()
    total = 0.0
    for i in range(0, len(windows), batch_size):
        w = torch.from_numpy(windows[i:i + batch_size])                 # (B, T)
        b, t = w.shape
        batch_x = to_model_input(x[w.reshape(-1)], device).reshape(b, t, *x.shape[1:])  # (B, T, C, H, W)
        batch_y = y[w[:, -1]].to(device)                                # label of the last frame
        preds = model(batch_x)
        loss = customized_loss(batch_y, preds, cfg["loss"], cfg["threshold"], dist)
        total += loss.item() * b
    return total / len(windows)


def train_one_gru(cfg, x, y, train_idx, val_idx, track_ids, device, out_dir):
    """Train one MobileNet+GRU model on contiguous frame sequences of length `seq_len`.
    Args:
        cfg (dict): Hyperparameter dictionary including ``seq_len`` in addition
            to the standard parameters used by ``train_one``.
        x (torch.Tensor): Raw images with shape ``(N, C, H, W)`` as ``uint8``.
        y (torch.Tensor): Steering labels with shape ``(N, 1)`` as ``float32``.
        train_idx (np.ndarray): Sorted 1D array of training frame indices.
        val_idx (np.ndarray): Sorted 1D array of validation frame indices.
        track_ids (np.ndarray | None): Per-frame track identifiers of shape
            ``(N,)`` used to prevent sequence windows from spanning across runs.
        device (torch.device): Target compute device.
        out_dir (str | Path): Output directory where ``model.pt`` and
            ``history.json`` will be saved.

    Raises:
        ValueError: If ``val_idx`` is empty.

    Returns:
        dict: Training summary dictionary (same structure as ``train_one``,
            with ``seq_len`` recorded inside ``config``).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])

    if len(val_idx) == 0:
        raise ValueError("Empty validation set: increase --val-frac")

    seq_len = int(cfg.get("seq_len", DEFAULTS["seq_len"]))
    # One window per frame: every training frame is a target, including the first
    # frames of a short correction run (missing history = first frame repeated).
    train_ends, train_windows = sequence_windows(train_idx, track_ids, seq_len)
    val_ends, val_windows = sequence_windows(val_idx, track_ids, seq_len)

    dist = [float(d) for d in class_distribution(y.numpy()[train_ends], cfg["threshold"])]

    arch = cfg.get("arch", "mobilenet_gru")
    cfg = dict(
        cfg,
        arch=arch,
        seq_len=seq_len,
        class_distribution=dist,
        img_size_wh=[Sample.IMG_W, Sample.IMG_H],
        normalization="uint8 / 255 -> [0, 1] (+ ImageNet mean/std in model)",
        n_train=int(len(train_ends)),
        n_val=int(len(val_ends)),
    )

    model = create_model(arch=cfg["arch"], dropout=cfg["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    transform = get_train_transforms(mode=cfg["da"])
    train_dataset = SequenceAugmentedDataset(x, y, train_windows, transform=transform)
    workers = cfg["num_workers"]
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,                          # shuffles independent sequence windows
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=workers > 0,
    )

    best_val, best_epoch, bad_epochs, history = float("inf"), 0, 0, []
    t0 = time.time()
    print(
        f"\n=== {out_dir.name}: arch={cfg['arch']} (seq_len={seq_len}), "
        f"{len(train_ends)} train / {len(val_ends)} val sequences, "
        f"class shares L/S/R = {dist[0]:.2f}/{dist[1]:.2f}/{dist[2]:.2f}, "
        f"augmentation {cfg['da']}"
    )

    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        total = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device, non_blocking=True)   # (B, T, C, H, W)
            batch_y = batch_y.to(device, non_blocking=True)   # (B, out_shape)

            optimizer.zero_grad()
            preds = model(batch_x)
            loss = customized_loss(batch_y, preds, cfg["loss"], cfg["threshold"], dist)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch_x)
        train_loss = total / len(train_dataset)

        val_loss = mean_loss_gru(model, x, y, val_windows, cfg, dist, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        msg = f"Epoch {epoch}/{cfg['max_epochs']} - loss: {train_loss:.4f} - val_loss: {val_loss:.4f}"
        if val_loss < best_val - cfg["min_delta"]:
            best_val, best_epoch, bad_epochs = val_loss, epoch, 0
            save_checkpoint(
                out_dir / "model.pt",
                model,
                cfg,
                best_epoch=best_epoch,
                best_val_loss=best_val,
            )
            msg += "  (best, saved)"
        else:
            bad_epochs += 1
        print(msg)

        if bad_epochs >= cfg["patience"]:
            print(f"Early stopping: no improvement for {cfg['patience']} epochs.")
            break

    summary = {
        "name": out_dir.name,
        "config": cfg,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "epochs_run": len(history),
        "train_seconds": round(time.time() - t0, 1),
        "history": history,
        "finished": True,
    }
    (out_dir / "history.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Best epoch {best_epoch}, val_loss {best_val:.4f} -> {out_dir / 'model.pt'}")
    return summary


if __name__ == "__main__":
    args = parse_args()
    cfg = dict(DEFAULTS, seq_len=args.seq_len, arch=args.arch, batch_size=args.batch_size, dropout=args.dropout, lr=args.lr,
               max_epochs=args.max_epochs, patience=args.patience, val_frac=args.val_frac,
               threshold=args.threshold, loss=args.loss, seed=args.seed,
               da=full_mode(args.da), num_workers=args.num_workers, smooth_window=args.smooth_window)

    device = get_device()
    print("device:", device)
    x, y, track_ids = load_train_data(args.data_dir)
    if cfg["smooth_window"] > 1:
        y = torch.from_numpy(smooth_labels(y.numpy(), track_ids, cfg["smooth_window"]))
    train_idx, val_idx = split_train_val(track_ids, len(x), cfg["val_frac"])


    out_dir = Path(args.models_dir) / (args.name or run_name(cfg))
    if cfg["arch"].lower() in GRU_ARCHS:
        train_one_gru(cfg, x, y, train_idx, val_idx, track_ids, device, out_dir)
    else:
        train_one(cfg, x, y, train_idx, val_idx, device, out_dir)

