"""
common.py - everything shared by training, grid search and evaluation.

The model, the loss, the input normalization and the train/val split live in
ONE place, so training and evaluation can never silently disagree.

Conventions used everywhere:
    - images are stored as uint8 0..255, RGB, and fed to the model as
      float32 in [0, 1]  (see to_model_input). The phone app must do the same:
      RGB -> PIL BOX resize to 128x128 -> divide by 255.
    - steering is column 0 of y, in [-1, 1], negative = left.
    - discrete classes: 0 = left (< -threshold), 1 = straight, 2 = right (> threshold).
"""

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class Sample:
    IMG_W = 128
    IMG_H = 128
    IMG_D = 3


OUT_SHAPE = 1
THRESHOLD = 0.2
SHORT_RUN_PREFIX = "correction"     # sample folders starting with this are short recovery runs
SEQUENCE_ARCHS = {"mobilenet_gru", "mobilenet_v3_small_gru"}   # models that read several frames
CLASS_NAMES = ["left", "straight", "right"]   # discrete labels -1, 0, 1


# ---------------------------------------------------------------------------
# Device / reproducibility
# ---------------------------------------------------------------------------

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():   # Apple Silicon
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    """Same seed -> same init, same shuffling -> runs can be compared fairly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)   # also seeds CUDA


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def to_chw_uint8(x):
    """numpy uint8 (N, H, W, C) or (N, C, H, W) -> torch uint8 tensor (N, C, H, W).
    Kept as uint8 (4x less memory than float32); converted per batch."""
    if x.ndim != 4:
        raise ValueError(f"Expected a 4D image array, got shape {x.shape}")
    hwc = (Sample.IMG_H, Sample.IMG_W, Sample.IMG_D)
    chw = (Sample.IMG_D, Sample.IMG_H, Sample.IMG_W)
    if x.shape[1:] == hwc:
        x = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
    elif x.shape[1:] != chw:
        raise ValueError(
            f"Images have shape {x.shape[1:]}, the model expects (H, W, C) = {hwc}. "
            f"Re-run prepare.py / prepare_test.py with --size {Sample.IMG_W}x{Sample.IMG_H}."
        )
    if x.dtype != np.uint8:
        raise ValueError(f"Expected uint8 images (0-255), got {x.dtype}")
    return torch.from_numpy(x)


def normalize(x_uint8):
    """THE normalization: uint8 0..255 -> float32 in [0, 1].
    Used for training (in the augmented dataset), evaluation AND, in the same
    spirit, the phone app. One single definition, used everywhere."""
    return x_uint8.float().div(255.0)


def to_model_input(batch_uint8, device):
    """uint8 batch -> normalized float batch on the device (validation, evaluation)."""
    return normalize(batch_uint8.to(device, non_blocking=True))


def _labels_2d(y):
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        y = y[:, None]
    if y.shape[1] != OUT_SHAPE:
        raise ValueError(
            f"Labels have {y.shape[1]} columns but the model has {OUT_SHAPE} output(s). "
            f"Run prepare.py with --y-mask 1 0 0 0 0 (steering only)."
        )
    return y


def load_train_data(data_dir="data"):
    """Returns x (torch uint8 N,C,H,W), y (torch float32 N,1), track_ids (numpy str or None)."""
    data_dir = Path(data_dir)
    x = np.load(data_dir / "X.npy")
    y = _labels_2d(np.load(data_dir / "y.npy"))
    if len(x) != len(y):
        raise ValueError(f"X.npy has {len(x)} frames but y.npy has {len(y)}")
    track_path = data_dir / "track_ids.npy"
    track_ids = np.load(track_path) if track_path.exists() else None
    return to_chw_uint8(x), torch.from_numpy(y), track_ids


def load_test_data(data_dir="data"):
    """Returns x (torch uint8), y (numpy float32 N,1 in {-1,0,1}), set_ids, image_names
    or None if prepare_test.py has not been run."""
    data_dir = Path(data_dir)
    if not (data_dir / "X_test.npy").exists():
        return None
    x = np.load(data_dir / "X_test.npy")
    y = _labels_2d(np.load(data_dir / "y_test.npy"))
    n = len(x)
    set_path, name_path = data_dir / "test_set_ids.npy", data_dir / "test_image_names.npy"
    set_ids = np.load(set_path) if set_path.exists() else np.array(["test"] * n)
    names = np.load(name_path) if name_path.exists() else np.array([str(i) for i in range(n)])
    return to_chw_uint8(x), y, set_ids, names


def split_train_val(track_ids, n, val_frac=0.1, short_prefix=SHORT_RUN_PREFIX, verbose=True):
    """Return (train_idx, val_idx) as sorted numpy int arrays.

    Two kinds of sample folders ("tracks"):
      - full runs (desert1, luigi2, ...): the last `val_frac` of each run (a
        contiguous block) goes to validation. Consecutive frames are almost
        identical, so a random split would leak near-copies into training.
      - short recovery runs (folders starting with `short_prefix`, e.g.
        correction1 ... correction109): too short to cut in two, so WHOLE runs
        go to validation: round(val_frac * number of runs) of them, picked with
        a fixed random generator -> the same runs every time (training,
        grid search and evaluation all get the same split).
    """
    if track_ids is None:
        print("  ! track_ids.npy not found: validation = last part of the whole dataset")
        cut = n - int(round(n * val_frac))
        return np.arange(cut), np.arange(cut, n)

    track_ids = np.asarray(track_ids)
    names = list(dict.fromkeys(track_ids.tolist()))           # unique, in order of appearance
    is_short = {t: bool(short_prefix) and t.startswith(short_prefix) for t in names}
    short = sorted(t for t in names if is_short[t])
    rng = np.random.default_rng(0)                            # fixed: independent of the training seed
    n_short_val = int(round(len(short) * val_frac))
    short_val = set(rng.permutation(short)[:n_short_val].tolist()) if short else set()

    train_parts, val_parts = [], []
    for t in names:
        idx = np.flatnonzero(track_ids == t)                  # frames of this run, in time order
        if is_short[t]:
            (val_parts if t in short_val else train_parts).append(idx)
        else:
            n_val = int(round(len(idx) * val_frac))
            train_parts.append(idx[: len(idx) - n_val])
            val_parts.append(idx[len(idx) - n_val:])

    train_idx = np.sort(np.concatenate(train_parts))
    val_idx = np.sort(np.concatenate(val_parts)) if val_parts else np.array([], dtype=np.int64)
    if verbose:
        print(f"  split: {len(names) - len(short)} full runs (last {val_frac:.0%} of each) + "
              f"{len(short)} '{short_prefix}*' runs ({len(short_val)} whole runs in validation) "
              f"-> {len(train_idx)} train / {len(val_idx)} val frames")
    return train_idx, val_idx


def sequence_windows(indices, group_ids, seq_len):
    """Frame windows for the sequence (GRU) models.

    For every frame t in `indices`, the window is the seq_len frames ending at t:
    [t - seq_len + 1, ..., t]. A window never crosses into another group (run /
    test sub-folder) nor outside `indices` (e.g. train vs val): when there is
    not enough history, the first available frame is repeated, e.g. for the
    2nd frame of a run with seq_len=4: [f0, f0, f0, f1].
    Every frame is a target, including the first frames of a short correction run.

    Returns (targets, windows): targets (M,) sorted frame indices,
    windows (M, seq_len) frame indices, windows[:, -1] == targets.
    """
    idx = np.sort(np.asarray(indices, dtype=np.int64))
    if len(idx) == 0:
        return idx, np.zeros((0, seq_len), dtype=np.int64)
    g = np.asarray(group_ids)[idx]
    new_block = np.ones(len(idx), dtype=bool)           # True where a contiguous block starts
    new_block[1:] = (idx[1:] != idx[:-1] + 1) | (g[1:] != g[:-1])
    block_first = idx[new_block][np.cumsum(new_block) - 1]   # first frame of each frame's block
    offsets = np.arange(seq_len) - (seq_len - 1)              # [-(T-1), ..., -1, 0]
    windows = np.maximum(idx[:, None] + offsets[None, :], block_first[:, None])
    return idx, windows


def to_classes(values, threshold=THRESHOLD):
    """Steering values (continuous or -1/0/1) -> class index 0=left, 1=straight, 2=right."""
    v = np.asarray(values, dtype=np.float32)
    if v.ndim > 1:
        v = v[:, 0]
    return np.where(v < -threshold, 0, np.where(v > threshold, 2, 1))


def class_distribution(y, threshold=THRESHOLD):
    counts = np.bincount(to_classes(y, threshold), minlength=3)
    return counts / max(counts.sum(), 1)


def smooth_labels(y, track_ids, window):
    """Centered moving average of the steering (column 0), computed INSIDE each track.
    y: numpy (N, 1). window: odd number of frames (1 = no smoothing).
    Near the start/end of a track, the average uses only the frames that exist."""
    if window <= 1:
        return y
    if track_ids is None:
        track_ids = np.zeros(len(y), dtype=int)       # whole dataset = one track
    y = y.copy()
    half = window // 2
    for t in np.unique(track_ids):
        idx = np.flatnonzero(track_ids == t)          # frames of this track, in order
        v = y[idx, 0].astype(np.float64)
        c = np.concatenate([[0.0], np.cumsum(v)])     # c[k] = sum of the first k values
        pos = np.arange(len(v))
        lo = np.clip(pos - half, 0, len(v))           # window [lo, hi) around each frame
        hi = np.clip(pos + half + 1, 0, len(v))
        y[idx, 0] = (c[hi] - c[lo]) / (hi - lo)       # sum of the window / its size
    return y


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def customized_loss(y_true, y_pred, loss="euclidean", threshold=THRESHOLD,
                    distribution=(0.22, 0.56, 0.22)):
    """Per-sample error, weighted by the inverse frequency of the steering class.

    y_true, y_pred: (B, OUT_SHAPE). Steering = column 0.
    loss: "euclidean" (with 1 output this is just |pred - true|) or "L2" (MSE + small output penalty)
    distribution: share of (left, straight, right) in the TRAINING set (computed in train_model.py)
    """
    dist = torch.as_tensor(distribution, dtype=y_pred.dtype, device=y_pred.device).clamp_min(1e-3)
    weight_class = 1.0 / dist
    weight_class = weight_class / weight_class.sum() * 3.0     # mean weight = 1

    if loss == "L2":
        l2_norm_cost = 0.001
        mse = torch.mean((y_pred - y_true) ** 2, dim=-1)
        l2_penalty = torch.sum(y_pred ** 2, dim=-1) / 2.0 * l2_norm_cost
        val = mse + l2_penalty
    elif loss == "euclidean":
        # Small epsilon (1e-8) prevents NaN gradients when y_pred == y_true
        val = torch.sqrt(torch.sum((y_pred - y_true) ** 2, dim=-1) + 1e-8)
    else:
        raise ValueError(f"Unsupported loss type: {loss}")

    # FIX: y_true is (B, 1). Using it directly in torch.where with val (B,) broadcast
    # everything to (B, B) and the class weights were averaged away.
    steer = y_true[:, 0]                                        # (B,)
    cls = torch.ones_like(steer, dtype=torch.long)              # 1 = straight
    cls[steer < -threshold] = 0                                 # left
    cls[steer > threshold] = 2                                  # right
    sample_weights = weight_class[cls]                          # (B,)

    return torch.mean(val * sample_weights)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
# MobileNetV3 + GRU
class MobileNetV3GRUSteering(nn.Module):
    """Temporal steering model combining MobileNetV3-Small with a GRU.

    Sequence input:  x of shape (N, T, 3, H, W), RGB float in [0, 1].
    Single-step inp: x of shape (N, 3, H, W) with optional `hidden` of shape (num_layers, N, hidden_size).
    Output:          preds of shape (N, out_shape) in (-1, 1), plus `hidden` if `return_hidden=True`.
    """

    def __init__(
        self,
        dropout=0.2,
        out_shape=OUT_SHAPE,
        hidden_size=128,
        num_layers=1,
        pretrained=True
    ):
        super().__init__()
        self.pretrained = pretrained
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)

        in_features = backbone.classifier[0].in_features
        self.features = backbone.features
        self.avgpool = backbone.avgpool

        self.frame_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, 128),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout),
        )

        self.gru = nn.GRU(
            input_size=128,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(hidden_size, out_shape),
        )

        self.register_buffer(
            "imagenet_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
        )

    def _normalize(self, x):
        if self.pretrained:
            mean = self.imagenet_mean.to(dtype=x.dtype)
            std = self.imagenet_std.to(dtype=x.dtype)
            return (x - mean) / std
        return x

    def encode_frames(self, frames):
        """Per-frame features: (N, C, H, W) float in [0, 1] -> (N, 128).
        In eval mode each frame is encoded independently of the others, so the
        features of a frame can be computed ONCE and reused in every window
        that contains it (used by predict_sequences and play.py)."""
        feat = self.avgpool(self.features(self._normalize(frames)))
        return self.frame_proj(feat)

    def predict_from_features(self, seq_feats, hidden=None, return_hidden=False):
        """(N, T, 128) features of T consecutive frames -> prediction for the LAST frame."""
        gru_out, next_hidden = self.gru(seq_feats, hidden)   # gru_out: (N, T, hidden_size)
        out = F.softsign(self.head(gru_out[:, -1, :]))
        if return_hidden:
            return out, next_hidden
        return out

    def forward(self, x, hidden=None, return_hidden=False):
        # Support both (N, T, C, H, W) sequences and single (N, C, H, W) frames
        if x.ndim == 4:
            x = x.unsqueeze(1)
        elif x.ndim != 5:
            raise ValueError(f"Expected 4D or 5D tensor, got shape {tuple(x.shape)}")
        n, t = x.shape[:2]
        seq_feats = self.encode_frames(x.reshape(n * t, *x.shape[2:])).reshape(n, t, -1)
        return self.predict_from_features(seq_feats, hidden, return_hidden)


# MobileNetV3
class MobileNetV3Steering(nn.Module):
    """Input: float32 (N, 3, H, W), RGB in [0, 1].
    Output: (N, out_shape) in (-1, 1).
    """

    def __init__(self, dropout=0.2, out_shape=OUT_SHAPE, pretrained=True):
        super().__init__()
        self.pretrained = pretrained

        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.backbone = mobilenet_v3_small(weights=weights)

        # Replace MobileNetV3's 1000-class head with a steering head matching the dataset output shape
        # we change the classifier part of the model, which is nn.Sequentiel block that uses the prior 
        # backbone features, to maje the 1000-class decision, instead we make it a continuous decision for steering
        in_features = self.backbone.classifier[0].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, out_shape),
        )

        # Registered as buffers so .to(device) moves them automatically without
        # treating them as trainable parameters.
        self.register_buffer(
            "imagenet_mean",    # the mean of the pixel values over the image for each channel
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "imagenet_std",     # the std of the pixel values over the image for each channel
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
        )

    def forward(self, x):
        # Expects x already scaled to float in [0, 1] (from AugmentedTensorDataset when training
        if self.pretrained:
            mean = self.imagenet_mean.to(dtype=x.dtype)
            std = self.imagenet_std.to(dtype=x.dtype)
            x = (x - mean) / std
        x = self.backbone(x)
        return F.softsign(x)

#  NVIDIA PilotNet
class PilotNet(nn.Module):
    """Input: float32 (N, 3, 128, 128), RGB in [0, 1] (use to_model_input).
    Output: (N, OUT_SHAPE) in (-1, 1)."""

    def __init__(self, dropout=0.2, out_shape=OUT_SHAPE):
        super().__init__()

        # first, 5 convolutional layers
        self.conv_layers = nn.Sequential(
            nn.Conv2d(Sample.IMG_D, 24, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(24, 36, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(36, 48, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, Sample.IMG_D, Sample.IMG_H, Sample.IMG_W)
            flattened_size = self.conv_layers(dummy).numel()   # 64*9*9 = 5184 for 128x128

        # then, 5 fully connected layers
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_size, 1164),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1164, 100),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(100, 50),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(50, 10),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(10, out_shape),
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return F.softsign(x)     # x / (1 + |x|), in (-1, 1)


#def create_model(dropout=0.2):
#    return PilotNet(dropout=dropout, out_shape=OUT_SHAPE)

def create_model(arch="pilotnet", dropout=0.2, out_shape=OUT_SHAPE, pretrained=True, gru_hidden_size=128, gru_num_layers=1):
    arch = arch.lower()
    if arch == "pilotnet":
        return PilotNet(dropout=dropout, out_shape=out_shape)
    if arch in ("mobilenet", "mobilenet_v3_small"):
        return MobileNetV3Steering(dropout=dropout, out_shape=out_shape, pretrained=pretrained)
    if arch in ("mobilenet_gru", "mobilenet_v3_small_gru"):
        return MobileNetV3GRUSteering(
            dropout=dropout,
            out_shape=out_shape,
            hidden_size=gru_hidden_size,
            num_layers=gru_num_layers,
            pretrained=pretrained,
        )

    raise ValueError(f"Unsupported model architecture: {arch}")


# ---------------------------------------------------------------------------
# Saving / loading / predicting
# ---------------------------------------------------------------------------

def save_checkpoint(path, model, config, **extra):
    """Weights + the config used to train them (only plain Python types inside)."""
    torch.save({"state_dict": model.state_dict(), "config": config, **extra}, path)


def load_model(path, device):
    """Load a checkpoint saved by save_checkpoint (or an old plain state_dict file)."""
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state, config = ckpt["state_dict"], ckpt.get("config", {})
    else:
        state, config = ckpt, {}          # e.g. the old model_weights.pt

    model = create_model(
        arch=config.get("arch", config.get("architecture", "pilotnet")),
        dropout=config.get("dropout", 0.0),
        pretrained=config.get("pretrained", True),
        gru_hidden_size=config.get("gru_hidden_size", 128),
        gru_num_layers=config.get("gru_num_layers", 1),
        ).to(device)

    model.load_state_dict(state)
    model.eval()                          # no dropout at inference
    return model, config


def is_sequence_model(model):
    return isinstance(model, MobileNetV3GRUSteering)


@torch.no_grad()
def predict(model, x_uint8, device, batch_size=256):
    """Continuous predictions (numpy float32, N x OUT_SHAPE), one frame at a time.
    For single-frame models. For a GRU model use predict_any / predict_sequences."""
    model.eval()
    out = []
    for i in range(0, len(x_uint8), batch_size):
        out.append(model(to_model_input(x_uint8[i:i + batch_size], device)).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def predict_sequences(model, x_uint8, group_ids, seq_len, device, batch_size=256):
    """GRU prediction for EVERY frame, using the seq_len frames that end at it
    (same windows as in training, see sequence_windows). x_uint8 must be in time
    order inside each group. Each frame is encoded once, then the windows reuse
    the features: about as fast as predict()."""
    model.eval()
    if group_ids is None:
        group_ids = np.zeros(len(x_uint8), dtype=np.int64)     # one single group
    feats = torch.cat([model.encode_frames(to_model_input(x_uint8[i:i + batch_size], device))
                       for i in range(0, len(x_uint8), batch_size)])          # (N, 128)
    targets, windows = sequence_windows(np.arange(len(x_uint8)), group_ids, seq_len)
    out = np.empty((len(x_uint8), OUT_SHAPE), dtype=np.float32)
    for i in range(0, len(windows), batch_size):
        w = torch.from_numpy(windows[i:i + batch_size]).to(feats.device)       # (B, T)
        out[targets[i:i + batch_size]] = model.predict_from_features(feats[w]).cpu().numpy()
    return out


def predict_any(model, config, x_uint8, group_ids, device, batch_size=256):
    """Predictions for any architecture.
    group_ids: one id per frame (track or test sub-folder): a GRU only uses
    history from the same group. Ignored by single-frame models."""
    if is_sequence_model(model):
        return predict_sequences(model, x_uint8, group_ids, config.get("seq_len", 8),
                                 device, batch_size)
    return predict(model, x_uint8, device, batch_size)


# ---------------------------------------------------------------------------
# Metrics (numpy only)
# ---------------------------------------------------------------------------

def regression_metrics(y_true, y_pred):
    d = np.asarray(y_pred, dtype=np.float64)[:, 0] - np.asarray(y_true, dtype=np.float64)[:, 0]
    return {"mae": float(np.mean(np.abs(d))), "rmse": float(np.sqrt(np.mean(d ** 2)))}


def classification_metrics(true_cls, pred_cls):
    """3-class metrics. Classes absent from the true labels are left out of the macro averages."""
    true_cls, pred_cls = np.asarray(true_cls), np.asarray(pred_cls)
    cm = np.zeros((3, 3), dtype=np.int64)           # rows = true, columns = predicted
    np.add.at(cm, (true_cls, pred_cls), 1)
    n = int(cm.sum())

    per_class, f1s, recalls = {}, [], []
    for k, name in enumerate(CLASS_NAMES):
        tp, support, predicted = cm[k, k], cm[k, :].sum(), cm[:, k].sum()
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else None
        f1 = 2 * tp / (support + predicted) if (support + predicted) else 0.0
        per_class[name] = {"precision": float(precision),
                           "recall": None if recall is None else float(recall),
                           "f1": float(f1), "support": int(support)}
        if support:
            f1s.append(f1)
            recalls.append(recall)

    return {
        "n": n,
        "accuracy": float(np.trace(cm) / n) if n else 0.0,
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        # predicted left when it was right, or the opposite: the worst error when driving
        "opposite_direction_rate": float((cm[0, 2] + cm[2, 0]) / n) if n else 0.0,
        # accuracy of always answering the most frequent class: accuracy must beat this
        "majority_baseline_accuracy": float(cm.sum(axis=1).max() / n) if n else 0.0,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def format_confusion_matrix(cm):
    cm = np.asarray(cm)
    lines = ["            pred: " + " ".join(f"{c:>9}" for c in CLASS_NAMES)]
    for k, name in enumerate(CLASS_NAMES):
        lines.append(f"  true {name:>9}: " + " ".join(f"{v:>9d}" for v in cm[k]))
    return "\n".join(lines)
