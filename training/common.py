"""Shared helpers for the PyTorch training scripts.

- canonicalize(): pass every training image through support.preprocessing,
  so training images look exactly like preprocessed uploads.
- augment(): random rotation / scale / shift / stroke thickness on a batch,
  so the model copes with how real people write.
- train_model(): one training loop with validation-based checkpoint choice.
"""
from __future__ import annotations

import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.stdout.reconfigure(line_buffering=True)  # show progress lines immediately

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from support.preprocessing import preprocess_image  # noqa: E402


def _canonical_one(image):
    try:
        return preprocess_image(image, 28)
    except ValueError:
        return None


def canonicalize(images, workers: int = 6, chunksize: int = 512):
    """Run preprocess_image on every image (in parallel). Blank -> None."""
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_canonical_one, images, chunksize=chunksize))


def augment(batch: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    """Random affine + stroke thickness changes for a (N, 1, 28, 28) batch."""
    n = batch.shape[0]
    angle = (torch.rand(n) * 2 - 1) * math.radians(12) * strength
    scale = 1 + (torch.rand(n) * 2 - 1) * 0.12 * strength
    shear = (torch.rand(n) * 2 - 1) * 0.15 * strength
    shift = (torch.rand(n, 2) * 2 - 1) * 0.08 * strength
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0] = cos
    theta[:, 0, 1] = -sin + shear
    theta[:, 1, 0] = sin
    theta[:, 1, 1] = cos
    theta[:, :, 2] = shift
    grid = F.affine_grid(theta, batch.shape, align_corners=False)
    out = F.grid_sample(batch, grid, align_corners=False, padding_mode="zeros")

    # thicker (dilate) or thinner (erode) strokes for some images
    pick = torch.rand(n)
    thick = F.max_pool2d(out, 3, stride=1, padding=1)
    thin = -F.max_pool2d(-out, 3, stride=1, padding=1)
    out = torch.where((pick < 0.25 * strength).view(n, 1, 1, 1), thick, out)
    out = torch.where(((pick > 1 - 0.12 * strength)).view(n, 1, 1, 1), thin, out)

    # re-normalise brightest ink to 1, like preprocess_image does
    peak = out.amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
    return (out / peak).clamp(0, 1)


@torch.no_grad()
def predict_all(model, x: torch.Tensor, batch_size: int = 1024) -> torch.Tensor:
    model.eval()
    return torch.cat([model(x[i:i + batch_size]).argmax(1) for i in range(0, len(x), batch_size)])


def train_model(model, x_train, y_train, x_val, y_val, *, epochs: int, batch_size: int = 256,
                lr: float = 3e-3, class_weights=None, label_smoothing: float = 0.1, log=print):
    """Train with AdamW + one-cycle LR; keep the weights with the best val accuracy."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = math.ceil(len(x_train) / batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=epochs * steps)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    best_acc, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        started = time.time()
        order = torch.randperm(len(x_train))
        total_loss = 0.0
        for i in range(steps):
            idx = order[i * batch_size:(i + 1) * batch_size]
            xb = augment(x_train[idx])
            loss = loss_fn(model(xb), y_train[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        val_acc = (predict_all(model, x_val) == y_val).float().mean().item()
        log(f"epoch {epoch:2d}/{epochs}  loss {total_loss / steps:.4f}  "
            f"val acc {val_acc:.4f}  ({time.time() - started:.0f}s)")
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best_acc, best_epoch


def to_tensor(arrays) -> torch.Tensor:
    return torch.from_numpy(np.stack(arrays).astype(np.float32)).unsqueeze(1)
