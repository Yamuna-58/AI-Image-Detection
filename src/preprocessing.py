"""Image loading, standardisation, adaptive multi-view generation and patch grids."""
from __future__ import annotations
import cv2
import numpy as np
from PIL import Image, ImageOps


def load_rgb(path) -> np.ndarray:
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return np.asarray(im)


def center_crop(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    y, x = (h - size) // 2, (w - size) // 2
    return img[y:y + size, x:x + size]


def standardize(img: np.ndarray, size: int):
    """Centre-crop to size x size. Native pixels are kept; only images smaller than `size` are upscaled."""
    h, w = img.shape[:2]
    upscaled = False
    if min(h, w) < size:
        s = size / min(h, w)
        img = cv2.resize(img, (max(size, round(w * s)), max(size, round(h * s))), interpolation=cv2.INTER_CUBIC)
        upscaled = True
    return np.ascontiguousarray(center_crop(img, size)), upscaled


def jpeg_roundtrip(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1].copy()


def make_views(img: np.ndarray, names, view_size: int = 224):
    """Adaptive multi-view: each view mimics a different real-world transformation."""
    out = []
    for n in names:
        if n == "native":      # paper: centre patch, NOT resized
            v = center_crop(img, view_size)
        elif n == "resized":   # whole image down-sampled (low-pass view)
            v = cv2.resize(img, (view_size, view_size), interpolation=cv2.INTER_AREA)
        elif n == "jpeg75":    # compression view
            v = center_crop(jpeg_roundtrip(img, 75), view_size)
        elif n == "blur":      # smoothing view
            v = center_crop(cv2.GaussianBlur(img, (0, 0), 1.0), view_size)
        else:
            raise ValueError(f"unknown view {n}")
        out.append(np.ascontiguousarray(v))
    return out


def patch_grid(img: np.ndarray, patch: int, stride: int):
    h, w = img.shape[:2]
    ys = sorted(set(list(range(0, h - patch + 1, stride)) + [h - patch]))
    xs = sorted(set(list(range(0, w - patch + 1, stride)) + [w - patch]))
    patches, coords = [], []
    for y in ys:
        for x in xs:
            patches.append(img[y:y + patch, x:x + patch])
            coords.append((x, y, x + patch, y + patch))
    return np.stack(patches), np.array(coords, dtype=np.int32)


def dhash(img: np.ndarray) -> int:
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def perturb(img: np.ndarray, name: str, seed: int = 0) -> np.ndarray:
    """Post-processing used for the robustness evaluation."""
    if name.startswith("jpeg_q"):
        return jpeg_roundtrip(img, int(name.split("q")[-1]))
    if name.startswith("downscale_"):
        f = float(name.split("_")[1]); h, w = img.shape[:2]
        small = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if name.startswith("blur_"):
        return cv2.GaussianBlur(img, (0, 0), float(name.split("_")[1]))
    if name.startswith("noise_"):
        rng = np.random.default_rng(seed)
        return np.clip(img.astype(np.float32) + rng.normal(0, float(name.split("_")[1]), img.shape), 0, 255).astype(np.uint8)
    raise ValueError(name)
