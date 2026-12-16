import random
import torch
import math
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision.transforms import v2
import torch.nn.functional as F

from common import normalize

# All filters below work on ONE image: float tensor [C, H, W] with values in [0, 1],
# or on a SEQUENCE of frames [T, C, H, W]: then the same random filter (same glare,
# same perspective, same blur direction...) is applied to every frame, like a phone
# that stays in the same position for the few seconds of the sequence.

# Order of the --da flags. The 2 last ones were added later: a 5-flag code from
# before (e.g. 11111) still works and means "car" and "border" off.
FILTER_NAMES = ["gaussian", "glare", "distortion", "color", "motion", "car", "border"]
N_FILTERS = len(FILTER_NAMES)


def full_mode(mode):
    """Check the --da flags and return them as a list of N_FILTERS values (0/1).
    Old 5-flag codes are completed with zeros (car and border off)."""
    mode = [int(m) for m in mode]
    if len(mode) not in (5, N_FILTERS) or any(m not in (0, 1) for m in mode):
        raise ValueError(f"mode must be 5 or {N_FILTERS} values that are 0 or 1, got {mode}")
    return mode + [0] * (N_FILTERS - len(mode))


class AddGaussianNoise(nn.Module):
    """Simulate gaussian noise ."""
    def __init__(self, noise_level=0.04, p=0.5):
        super().__init__()
        self.noise_level = noise_level
        self.p = p

    def forward(self, img):
        if random.random() > self.p:
            return img
        noise = torch.randn_like(img) * self.noise_level
        return torch.clamp(img + noise, 0.0, 1.0)


class AddMotionBlur(nn.Module):
    """Simulate blur effect [C, H, W]."""
    def __init__(self, kernel_size=5, p=0.5):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size should be odd"
        self.kernel_size = kernel_size
        self.p = p

    def forward(self, img):
        if random.random() > self.p:
            return img

        k = self.kernel_size
        center = k // 2
        angle = random.uniform(0, math.pi)

        kernel = torch.zeros((k, k), device=img.device, dtype=img.dtype)
        for i in range(k):
            offset = i - center
            x = int(round(center + offset * math.cos(angle)))
            y = int(round(center + offset * math.sin(angle)))
            if 0 <= x < k and 0 <= y < k:
                kernel[y, x] = 1.0

        kernel = kernel / kernel.sum()

        # [C, H, W] or [T, C, H, W] -> [1, T*C, H, W]: every channel of every frame
        # is blurred with the same kernel
        shape = img.shape
        flat = img.reshape(1, -1, shape[-2], shape[-1])
        c = flat.shape[1]
        kernel = kernel.view(1, 1, k, k).repeat(c, 1, 1, 1)

        img_padded = F.pad(flat, (center, center, center, center), mode="reflect")
        blurred = F.conv2d(img_padded, kernel, groups=c)

        return blurred.reshape(shape)


class AddScreenGlare(nn.Module):
    """Simulate glare on the screen"""
    def __init__(self, p=0.5, max_intensity=0.7):
        super().__init__()
        self.p = p
        self.max_intensity = max_intensity

    def forward(self, img):
        if random.random() > self.p:
            return img

        h, w = img.shape[-2:]                 # works for [C, H, W] and [T, C, H, W]
        cx = random.randint(0, w - 1)
        cy = random.randint(0, h - 1)
        radius = random.randint(max(4, h // 6), max(8, h // 2))
        intensity = random.uniform(0.3, self.max_intensity)

        y, x = torch.meshgrid(
            torch.arange(h, device=img.device, dtype=img.dtype),
            torch.arange(w, device=img.device, dtype=img.dtype),
            indexing="ij",
        )
        dist2 = (x - cx) ** 2 + (y - cy) ** 2
        glare = intensity * torch.exp(-dist2 / (2.0 * (radius / 2.0) ** 2))

        return torch.clamp(img + glare.unsqueeze(0), 0.0, 1.0)


class HideCar(nn.Module):
    """Cover the player's kart with a box filled with the image's mean color.

    Why: the kart sprite turns when the player steers, so the model can read
    the steering from the sprite instead of from the road (a shortcut). When
    the model drives, the sprite shows the model's OWN previous steering, and
    the shortcut no longer means anything.

    box: (x0, y0, x1, y1) as fractions of the width / height. Measured on
    640x480 screenshots of Kalimari Desert, Luigi Raceway and Moo Moo Farm
    (Mario, Yoshi, Donkey Kong): the kart is always in x 0.38-0.65, y 0.46-0.78.
    The camera follows the kart, so it stays at the same place on the screen.
    The box is enlarged at random by up to `jitter` on each side, so the model
    does not learn its exact edges, and it always covers the kart.
    """
    def __init__(self, p=0.5, box=(0.38, 0.46, 0.65, 0.78), jitter=0.03):
        super().__init__()
        self.p = p
        self.box = box
        self.jitter = jitter

    def forward(self, img):
        if random.random() > self.p:
            return img
        h, w = img.shape[-2:]                 # works for [C, H, W] and [T, C, H, W]
        x0, y0, x1, y1 = self.box
        j = self.jitter
        x0, y0 = x0 - random.uniform(0, j), y0 - random.uniform(0, j)
        x1, y1 = x1 + random.uniform(0, j), y1 + random.uniform(0, j)
        c0, c1 = max(0, int(x0 * w)), min(w, math.ceil(x1 * w))
        r0, r1 = max(0, int(y0 * h)), min(h, math.ceil(y1 * h))

        out = img.clone()
        out[..., r0:r1, c0:c1] = img.mean(dim=(-2, -1), keepdim=True)   # mean color of each channel
        return out


class HideBorders(nn.Module):
    """Black bands of random width along the 4 sides of the image, like the
    edge of the screen cut by the phone's framing or hidden by the TV frame.
    Each side gets its own width, between 0 and max_frac of the image size.
    """
    def __init__(self, p=0.5, max_frac=0.10):
        super().__init__()
        self.p = p
        self.max_frac = max_frac

    def forward(self, img):
        if random.random() > self.p:
            return img
        h, w = img.shape[-2:]
        top, bottom = (int(random.uniform(0, self.max_frac) * h) for _ in range(2))
        left, right = (int(random.uniform(0, self.max_frac) * w) for _ in range(2))

        out = img.clone()
        out[..., :top, :] = 0.0
        out[..., h - bottom:, :] = 0.0       # bottom = 0 -> empty slice, nothing changes
        out[..., :, :left] = 0.0
        out[..., :, w - right:] = 0.0
        return out


def get_train_transforms(mode=None, always=False):
    """
    Build the augmentation pipeline from 5 flags (1 = use the filter):
    - none :     [0,0,0,0,0,0,0]   -> returns None (no augmentation)
    - gaussian:  [1,0,0,0,0,0,0]
    - glare:     [0,1,0,0,0,0,0]
    - distortion:[0,0,1,0,0,0,0]
    - color:     [0,0,0,1,0,0,0]
    - motion:    [0,0,0,0,1,0,0]
    - car:       [0,0,0,0,0,1,0]   (hide the player's kart)
    - border:    [0,0,0,0,0,0,1]   (hide the edges of the image)
    Flags can be combined, e.g. [1,1,1,1,1,1,1] = all filters.
    5 flags (old codes) are accepted: car and border are then off.

    always=True sets every probability to 1 (used by preview_augmentation.py
    to SEE each filter; never for training).

    The filters are applied in the order a real phone photo is made, not in
    the order of the flags: hidden kart (on the game image itself, so the box
    follows the kart through the perspective) -> glare on the screen -> phone
    viewpoint (distortion) -> phone framing (border) -> phone moving (motion
    blur) -> camera colors -> sensor noise.
    """
    mode = full_mode(mode if mode is not None else [0] * N_FILTERS)

    def p(default):
        return 1.0 if always else default

    gaussian, glare, distortion, color, motion, car, border = mode
    transforms = []
    if car:
        transforms.append(HideCar(p=p(0.5)))
    if glare:
        transforms.append(AddScreenGlare(p=p(0.5), max_intensity=0.7))
    if distortion:
        transforms.append(v2.RandomPerspective(distortion_scale=0.25, p=p(0.7), fill=0))
    if border:
        transforms.append(HideBorders(p=p(0.5), max_frac=0.10))
    if motion:
        transforms.append(AddMotionBlur(kernel_size=5, p=p(0.4)))
    if color:
        transforms.append(v2.RandomApply(
            [v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)],
            p=p(0.7)))
    if gaussian:
        transforms.append(AddGaussianNoise(noise_level=0.04, p=p(0.5)))

    if not transforms:
        return None     # v2.Compose([]) raises "Pass at least one transform"
    return v2.Compose(transforms)


class AugmentedTensorDataset(Dataset):
    """Replace TensorDataset by applying the filters in __getitem__.

    x_tensor: uint8 images (N, C, H, W), y_tensor: labels (N, 1).
    indices: which frames belong to this dataset (e.g. the training split).
        Using indices avoids copying the images (x[train_idx] would copy ~1 GB).
    Returns float images in [0, 1] (normalized HERE, so the training loop
    must not divide by 255 again).
    """
    def __init__(self, x_tensor, y_tensor, transform=None, indices=None):
        self.x = x_tensor
        self.y = y_tensor
        self.transform = transform
        self.indices = indices if indices is not None else torch.arange(len(x_tensor))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        img = normalize(self.x[idx])          # uint8 0..255 -> float [0, 1]
        label = self.y[idx]

        if self.transform is not None:
            img = self.transform(img)
            img = img.clamp(0.0, 1.0)         # safety: stay in [0, 1]

        return img, label

class SequenceAugmentedDataset(Dataset):
    """Dataset of frame sequences for the GRU model.

    windows: (M, T) frame indices from common.sequence_windows; row i is the
        sequence whose LAST frame is the one to predict.
    Returns (seq_x, target_y): seq_x (T, C, H, W) float in [0, 1], target_y = label of the last frame.
    The augmentation is drawn ONCE per sequence and applied to all its frames.
    """

    def __init__(self, x, y, windows, transform=None):
        self.x = x
        self.y = y
        self.windows = torch.as_tensor(windows, dtype=torch.long)
        self.transform = transform

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        w = self.windows[i]                    # (T,) frame indices
        seq_x = normalize(self.x[w])           # (T, C, H, W), uint8 -> float [0, 1]
        if self.transform is not None:
            seq_x = self.transform(seq_x).clamp(0.0, 1.0)
        return seq_x, self.y[w[-1]]
