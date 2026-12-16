"""Data pipeline for Jenith Vision ImageNet-1K training (exact torchvision parity)."""

import math
import os
import pickle
import random

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T1
from torchvision.transforms import v2 as T

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SCALE = (0.08, 1.0)
RATIO = (3.0 / 4.0, 4.0 / 3.0)


def scan(root, split, cache=None):
    """ImageFolder file list (sorted classes, sorted files): [(path, label)], classes."""
    if cache and os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)
    d = os.path.join(root, split)
    classes = sorted(e.name for e in os.scandir(d) if e.is_dir())
    samples = []
    for i, c in enumerate(classes):
        cd = os.path.join(d, c)
        for name in sorted(os.listdir(cd)):
            samples.append((os.path.join(cd, name), i))
    out = (samples, classes)
    if cache:
        with open(cache + ".tmp", "wb") as f:
            pickle.dump(out, f)
        os.replace(cache + ".tmp", cache)
    return out


def rrc_params(w, h):
    dummy = torch.empty(1, h, w)
    return T1.RandomResizedCrop.get_params(dummy, SCALE, RATIO)


class TrainSet(torch.utils.data.Dataset):
    """-> (uint8 tensor (S, S, 3) after crop / flip / RandAugment, label)."""

    def __init__(self, samples, size, draft=True, randaug=(2, 9), flip=0.5):
        self.samples = samples
        self.size = int(size)
        self.draft = bool(draft)
        self.flip = float(flip)
        self.ra = T.RandAugment(num_ops=randaug[0], magnitude=randaug[1]) if randaug and randaug[0] else None

    def __len__(self):
        return len(self.samples)

    def load_crop(self, path, params=None):
        S = self.size
        im = Image.open(path)
        w0, h0 = im.size
        i, j, h, w = params if params is not None else rrc_params(w0, h0)
        if self.draft and im.format == "JPEG":
            k = min(h, w) // S
            if k >= 2:
                k = 8 if k >= 8 else (4 if k >= 4 else 2)
                im.draft("RGB", ((w0 + k - 1) // k, (h0 + k - 1) // k))
        im = im.convert("RGB")
        w1, h1 = im.size
        self.last_drafted = (w1, h1) != (w0, h0)
        if not self.last_drafted:
            return im.crop((j, i, j + w, i + h)).resize((S, S), Image.BILINEAR)
        fx, fy = w1 / w0, h1 / h0
        return im.resize((S, S), Image.BILINEAR, box=(j * fx, i * fy, (j + w) * fx, (i + h) * fy))

    def __getitem__(self, idx):
        path, y = self.samples[idx]
        im = self.load_crop(path)
        if torch.rand(1).item() < self.flip:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        if self.ra is not None:
            im = self.ra(im)
        return torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()), y


class EvalSet(torch.utils.data.Dataset):
    """Exact test transform, uint8 out: Resize(256 * S / 224) -> CenterCrop(S)."""

    def __init__(self, samples, size=224):
        self.samples = samples
        self.tf = T.Compose([T.Resize(int(size * 256 / 224)), T.CenterCrop(size)])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, y = self.samples[idx]
        im = self.tf(Image.open(path).convert("RGB"))
        return torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()), y


def _seed_worker(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def loader(ds, batch, workers, shuffle, drop_last, generator=None, prefetch=4):
    kw = dict(num_workers=workers, pin_memory=True, persistent_workers=workers > 0, worker_init_fn=_seed_worker)
    if workers > 0:
        kw["prefetch_factor"] = prefetch
    return torch.utils.data.DataLoader(
        ds, batch_size=batch, shuffle=shuffle, drop_last=drop_last, generator=generator, **kw
    )


class GpuFinish:
    """uint8 (B, S, S, 3) -> normalized float (B, 3, S, S) on GPU + RandomErasing."""

    def __init__(self, device="cuda", erasing_p=0.25, scale=(0.02, 0.33), ratio=(0.3, 3.3), seed=0):
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1) * 255.0
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1) * 255.0
        self.p, self.scale, self.log_ratio = float(erasing_p), scale, (math.log(ratio[0]), math.log(ratio[1]))
        self.gen = torch.Generator().manual_seed(seed)

    def erase_box(self, H, W):
        area = H * W
        for _ in range(10):
            erase_area = area * torch.empty(1).uniform_(self.scale[0], self.scale[1], generator=self.gen).item()
            aspect = math.exp(torch.empty(1).uniform_(self.log_ratio[0], self.log_ratio[1], generator=self.gen).item())
            h = int(round(math.sqrt(erase_area * aspect)))
            w = int(round(math.sqrt(erase_area / aspect)))
            if not (h < H and w < W):
                continue
            i = torch.randint(0, H - h + 1, size=(1,), generator=self.gen).item()
            j = torch.randint(0, W - w + 1, size=(1,), generator=self.gen).item()
            return i, j, h, w
        return None

    def __call__(self, x_u8, train=True):
        x = x_u8.permute(0, 3, 1, 2).float()
        x = (x - self.mean) / self.std
        if train and self.p > 0:
            B, _, H, W = x.shape
            hit = torch.rand(B, generator=self.gen) < self.p
            for b in torch.nonzero(hit).flatten().tolist():
                box = self.erase_box(H, W)
                if box is not None:
                    i, j, h, w = box
                    x[b, :, i:i + h, j:j + w] = 0.0
        return x.contiguous()


def _rand_bbox(w, h, lam):
    r = math.sqrt(1.0 - lam)
    cw, ch = int(w * r), int(h * r)
    cx, cy = random.randint(0, w), random.randint(0, h)
    x1, y1 = max(cx - cw // 2, 0), max(cy - ch // 2, 0)
    x2, y2 = min(cx + cw // 2, w), min(cy + ch // 2, h)
    return x1, y1, x2, y2


def mix_batch(images, targets, mix_prob=1.0, switch_prob=0.5, mixup_alpha=0.8, cutmix_alpha=1.0):
    """One Mixup or CutMix draw per micro-batch."""
    if random.random() > mix_prob:
        return images, targets, targets, 1.0
    idx = torch.randperm(images.size(0), device=images.device)
    if random.random() < switch_prob and mixup_alpha > 0:
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        images = lam * images + (1 - lam) * images[idx]
        return images, targets, targets[idx], lam
    if cutmix_alpha > 0:
        lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
        _, _, h, w = images.shape
        x1, y1, x2, y2 = _rand_bbox(w, h, lam)
        if x2 > x1 and y2 > y1:
            images = images.clone()
            images[:, :, y1:y2, x1:x2] = images[idx, :, y1:y2, x1:x2]
            lam = 1.0 - (x2 - x1) * (y2 - y1) / (w * h)
            return images, targets, targets[idx], lam
    return images, targets, targets, 1.0
