import random
import torch
import math
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision.transforms import v2
import torch.nn.functional as F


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
    """SImulate glare on the screen"""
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


def get_train_transforms(mode=[]):
    """
    Choose the filter:
    - none :     [0,0,0,0,0]
    - gaussian:  [1,0,0,0,0]
    - glare:     [0,1,0,0,0]
    - distortion:[0,0,1,0,0]
    - color:     [0,0,0,1,0]
    - motion:    [0,0,0,0,1]
    """


    if len(mode) != 5: 
        print("Bad array length")
        return 
    
    transforms = [] 

    if mode[0]: 
        transforms += [
            AddGaussianNoise(noise_level=0.04, p=1),
        ]
    if mode[1]: 
        transforms += [
            AddScreenGlare(p=1, max_intensity=0.7),
        ]
    if mode[2]:
        transforms += [
            v2.RandomPerspective(distortion_scale=0.25, p=1, fill=0),
        ]
    if mode[3]:
        transforms += [
            v2.RandomApply(
                [v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)],
                p=0.7,)
        ]
    if mode[4]:
        transforms += [
            AddMotionBlur(kernel_size=5, p=1)
        ]

    if not transforms:
        return v2.Identity()
    return v2.Compose(transforms)


class AugmentedTensorDataset(Dataset):
    """Replace TensorDataset  by applying filter in __getitem__."""
    def __init__(self, x_tensor, y_tensor, transform=None):
        self.x = x_tensor
        self.y = y_tensor
        self.transform = transform

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        img = self.x[idx]
        label = self.y[idx]

        if self.transform is not None:
            img = self.transform(img)

        return img, label


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image

    # --- Option A : Charger une image .png / .jpg ---
    img_path = "samples/desert1/img_56.png"  # <-- Remplace par le chemin d'une de tes images
    img_pil = Image.open(img_path).convert("RGB").resize((200, 66), Image.Resampling.BOX)
    # Conversion en tenseur PyTorch [C, H, W] normalisé entre 0.0 et 1.0
    img_tensor = torch.from_numpy(np.asarray(img_pil, dtype=np.float32) / 255.0).permute(2, 0, 1)

    # --- Option B : Charger directement la 1ère image de data/X.npy ---
    # x = np.load("data/X.npy")[0]  # shape (H, W, 3) en uint8
    # img_tensor = torch.from_numpy(x.astype(np.float32) / 255.0).permute(2, 0, 1)

    # Configurations à tester visuellement
    tests = [
        ("Originale",  [0, 0, 0, 0, 0]),
        ("Gaussian",   [1, 0, 0, 0, 0]),
        ("Glare",      [0, 1, 0, 0, 0]),
        ("Distortion", [0, 0, 1, 0, 0]),
        ("Color",      [0, 0, 0, 1, 0]),
        ("Motion",     [0, 0, 0, 0, 1]),
        ("Tous (x1)",  [1, 1, 1, 1, 1]),
        ("Tous (x2)",  [1, 1, 1, 1, 1]),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(16, 5))

    for ax, (title, mode) in zip(axes.flat, tests):
        transform = get_train_transforms(mode)
        out = transform(img_tensor)

        # Matplotlib attend [H, W, C] en NumPy entre 0 et 1
        img_vis = out.permute(1, 2, 0).clamp(0, 1).numpy()
        ax.imshow(img_vis)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.show()