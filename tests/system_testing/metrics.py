from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def to_array(images) -> np.ndarray:
    img = images[0] if isinstance(images, (list, tuple)) else images
    if isinstance(img, Image.Image):
        return np.asarray(img).astype(np.float32)
    if torch.is_tensor(img):
        t = img.detach().float().cpu()
        if t.ndim == 4:
            t = t[0]
        return t.numpy()
    return np.asarray(img, dtype=np.float32)


def stats(a: np.ndarray, b: np.ndarray) -> dict:
    diff = np.abs(a - b)
    return {
        "max_abs": float(diff.max()) if diff.size else None,
        "mean_abs": float(diff.mean()) if diff.size else None,
        "mse": float(np.mean((a - b) ** 2)) if diff.size else None,
        "shape_a": list(a.shape),
        "shape_b": list(b.shape),
        "allclose_1e5": bool(np.allclose(a, b, rtol=1e-5, atol=1e-5)),
        "allclose_1e3": bool(np.allclose(a, b, rtol=1e-3, atol=1e-3)),
        "allclose_1e2": bool(np.allclose(a, b, rtol=1e-2, atol=1.0)),
    }
