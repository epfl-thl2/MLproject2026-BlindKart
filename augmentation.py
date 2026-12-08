import random
import torch
import math
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision.transforms import v2
import torch.nn.functional as F

from common import normalize

# All filters below work on ONE image: float tensor [C, H, W] with values in [0, 1].

FILTER_NAMES = ["gaussian", "glare", "distortion", "color", "motion"]   # order of the mode bits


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

        c = img.shape[0]
        kernel = kernel.view(1, 1, k, k).repeat(c, 1, 1, 1)

        img_padded = F.pad(img.unsqueeze(0), (center, center, center, center), mode="reflect")
        blurred = F.conv2d(img_padded, kernel, groups=c)

        return blurred.squeeze(0)


class AddScreenGlare(nn.Module):
    """Simulate glare on the screen"""
    def __init__(self, p=0.5, max_intensity=0.7):
        super().__init__()
        self.p = p
        self.max_intensity = max_intensity

    def forward(self, img):
        if random.random() > self.p:
            return img

        _, h, w = img.shape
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


def get_train_transforms(mode=None, always=False):
    """
    Build the augmentation pipeline from 5 flags (1 = use the filter):
    - none :     [0,0,0,0,0]   -> returns None (no augmentation)
    - gaussian:  [1,0,0,0,0]
    - glare:     [0,1,0,0,0]
    - distortion:[0,0,1,0,0]
    - color:     [0,0,0,1,0]
    - motion:    [0,0,0,0,1]
    Flags can be combined, e.g. [1,1,1,1,1] = all filters.

    always=True sets every probability to 1 (used by preview_augmentation.py
    to SEE each filter; never for training).

    The filters are applied in the order a real phone photo is made, not in
    the order of the flags: glare on the screen -> phone viewpoint
    (distortion) -> phone moving (motion blur) -> camera colors -> sensor noise.
    """
    if mode is None:
        mode = [0, 0, 0, 0, 0]
    if len(mode) != 5 or any(m not in (0, 1) for m in mode):
        raise ValueError(f"mode must be 5 values that are 0 or 1, got {mode}")

    def p(default):
        return 1.0 if always else default

    gaussian, glare, distortion, color, motion = mode
    transforms = []
    if glare:
        transforms.append(AddScreenGlare(p=p(0.5), max_intensity=0.7))
    if distortion:
        transforms.append(v2.RandomPerspective(distortion_scale=0.25, p=p(0.7), fill=0))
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
    """Returns (seq_x, target_y) where seq_x has shape (T, C, H, W) in [0, 1]."""

    def __init__(self, x, y, end_indices, seq_len, transform=None):
        self.x = x
        self.y = y
        self.end_indices = torch.as_tensor(end_indices, dtype=torch.long)
        self.seq_len = seq_len
        self.transform = transform

    def __len__(self):
        return len(self.end_indices)

    def __getitem__(self, item):
        end_idx = int(self.end_indices[item])
        start_idx = end_idx - self.seq_len + 1
        frames = []
        for idx in range(start_idx, end_idx + 1):
            img = normalize(self.x[idx])          # uint8 0..255 -> float [0, 1]
            label = self.y[idx]
            if self.transform is not None:
                img = self.transform(img)
                img = img.clamp(0.0, 1.0)         # safety: stay in [0, 1]

            frames.append(img)
        seq_x = torch.stack(frames, dim=0)   # (T, C, H, W)
        return seq_x, self.y[end_idx]
