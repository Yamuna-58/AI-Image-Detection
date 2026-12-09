"""Multi-scale / multi-view aggregation and local-evidence statistics."""
from __future__ import annotations
import numpy as np


def global_descriptor(views: np.ndarray) -> np.ndarray:
    """views (N,V,D) -> (N,D): mean over the adaptive views (fine|mid|global blocks kept in place)."""
    return views.mean(axis=1)


def view_consistency(views: np.ndarray) -> np.ndarray:
    """Mean pairwise cosine similarity between views (low = the image changes a lot under post-processing)."""
    v = views / (np.linalg.norm(views, axis=2, keepdims=True) + 1e-8)
    sims = np.einsum("nvd,nwd->nvw", v, v)
    V = views.shape[1]
    return (sims.sum((1, 2)) - V) / (V * (V - 1))


def patch_stats(p: np.ndarray) -> np.ndarray:
    """p (N,P) patch AI-probabilities -> 8 order statistics that do not depend on a particular patch position."""
    s = np.sort(p, axis=1)
    top2 = s[:, -2:].mean(1)
    return np.stack([s[:, -1], s[:, 0], p.mean(1), p.std(1), np.percentile(p, 90, axis=1),
                     (p > 0.5).mean(1), top2, s[:, -1] - np.median(p, axis=1)], axis=1).astype(np.float32)


STAT_NAMES = ["max", "min", "mean", "std", "p90", "frac>0.5", "top2_mean", "max-median"]


def pixel_map(patch_probs: np.ndarray, coords: np.ndarray, h: int, w: int) -> np.ndarray:
    """Average the AI-probability of every patch covering a pixel (NaN where no patch reaches)."""
    acc = np.zeros((h, w), np.float32); cnt = np.zeros((h, w), np.float32)
    for p, (x0, y0, x1, y1) in zip(patch_probs, coords):
        acc[y0:y1, x0:x1] += p; cnt[y0:y1, x0:x1] += 1
    out = np.full((h, w), np.nan, np.float32)
    ok = cnt > 0
    out[ok] = acc[ok] / cnt[ok]
    return out
