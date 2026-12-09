"""Multi-scale ResNet101 feature extractor (fine = layer2, mid = layer3, global = layer4 GAP)
plus a torch-free DebugExtractor used ONLY by tests/smoke_test.py to check the plumbing."""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np
from .utils import FEAT_DIM, P, load_config
from .preprocessing import make_views, patch_grid, load_rgb, standardize


class ResNetMultiScale:
    dim = FEAT_DIM

    def __init__(self, cfg, device=None, verbose=True):
        import torch, torchvision
        self.torch = torch
        self.cfg = cfg
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = Path(cfg["_root"]) / cfg["backbone"]["qufvd_checkpoint"]
        mode = cfg["backbone"]["weights"]
        if mode == "auto":
            mode = "qufvd" if ck.exists() else "imagenet"
        if mode == "qufvd":
            m = torchvision.models.resnet101(weights=None)
            sd = torch.load(ck, map_location="cpu")
            sd = sd.get("state_dict", sd)
            sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
            missing, _ = m.load_state_dict(sd, strict=False)
            assert all(k.startswith("fc.") for k in missing), f"checkpoint mismatch: {missing}"
        elif mode == "random":      # ONLY for tests/test_torch_extractor.py (shape/gradient checks); never for real results
            m = torchvision.models.resnet101(weights=None)
        elif mode == "imagenet":
            m = torchvision.models.resnet101(weights=torchvision.models.ResNet101_Weights.IMAGENET1K_V2)
        else:
            raise ValueError(mode)
        self.weights_source = mode
        if verbose:
            print(f"[extractor] ResNet101 weights: {mode} | device: {self.device}")
        self.m = m.eval().to(self.device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    # --- tensors -----------------------------------------------------------
    def to_tensor(self, arrs):
        x = self.torch.from_numpy(np.stack(arrs)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        return (x - self.mean) / self.std

    def maps(self, x):
        m = self.m
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        x = m.layer1(x)
        l2 = m.layer2(x)
        l3 = m.layer3(l2)
        l4 = m.layer4(l3)
        return l2, l3, l4

    @staticmethod
    def gap_concat(l2, l3, l4, torch):
        return torch.cat([l2.mean((2, 3)), l3.mean((2, 3)), l4.mean((2, 3))], dim=1)

    def features(self, arrs, batch_size=None):
        bs = batch_size or self.cfg["backbone"]["batch_size"]
        out = []
        with self.torch.no_grad():
            for i in range(0, len(arrs), bs):
                l2, l3, l4 = self.maps(self.to_tensor(arrs[i:i + bs]))
                out.append(self.gap_concat(l2, l3, l4, self.torch).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    # --- public API --------------------------------------------------------
    def extract_image(self, img_std: np.ndarray):
        d = self.cfg["data"]
        views = make_views(img_std, self.cfg["views"])
        patches, coords = patch_grid(img_std, d["patch_size"], d["patch_stride"])
        return {"views": self.features(views), "patches": self.features(list(patches)), "coords": coords}


class DebugExtractor:
    """NOT a real detector. Hand-crafted spectral statistics, randomly projected to 3584-D.
    Exists only so the data/training/evaluation plumbing can be tested without PyTorch."""
    dim = FEAT_DIM
    weights_source = "debug"

    def __init__(self, cfg):
        self.cfg = cfg
        self.proj = np.random.default_rng(0).normal(size=(40, FEAT_DIM)).astype(np.float32) / 6

    def _vec(self, a):
        g = a.astype(np.float32).mean(2)
        g = g - g.mean()
        F = np.abs(np.fft.fftshift(np.fft.fft2(g))) + 1e-6
        h, w = g.shape
        yy, xx = np.mgrid[:h, :w]
        r = np.hypot(yy - h / 2, xx - w / 2) / (min(h, w) / 2)
        bins = [np.log(F[(r >= i / 16) & (r < (i + 1) / 16)].mean()) for i in range(16)]
        dx = np.abs(np.diff(g, axis=1)).mean(); dy = np.abs(np.diff(g, axis=0)).mean()
        col = np.fft.fft(g.mean(0)); per8 = np.log(np.abs(col[len(col) // 8]) + 1e-6)
        row = np.fft.fft(g.mean(1)); per8b = np.log(np.abs(row[len(row) // 8]) + 1e-6)
        v = np.zeros(40, np.float32)
        v[:16] = bins; v[16] = dx; v[17] = dy; v[18] = per8; v[19] = per8b; v[20] = g.std()
        return v

    def features(self, arrs, batch_size=None):
        return np.stack([self._vec(a) @ self.proj for a in arrs]).astype(np.float32)

    def extract_image(self, img_std):
        d = self.cfg["data"]
        views = make_views(img_std, self.cfg["views"])
        patches, coords = patch_grid(img_std, d["patch_size"], d["patch_stride"])
        return {"views": self.features(views), "patches": self.features(list(patches)), "coords": coords}


# ---------------------------------------------------------------------------
# Disk cache (resumable): one .npz per image
# ---------------------------------------------------------------------------
def _coverage(row, coords, size, processed_root):
    """Fraction of every patch that is AI-generated, taken from the ground-truth mask."""
    n = len(coords)
    if row["label"] == "ai_synthetic":
        return np.ones(n, np.float32)
    if row["label"] == "real" or not isinstance(row.get("mask", ""), str) or row["mask"] == "":
        return np.zeros(n, np.float32)
    import cv2
    m = cv2.imread(str(processed_root / row["mask"]), cv2.IMREAD_GRAYSCALE)
    m = (m > 127).astype(np.float32)
    return np.array([m[y0:y1, x0:x1].mean() for x0, y0, x1, y1 in coords], np.float32)


def extract_dataset(cfg, extractor, manifest, cache_dir: Path, processed_root: Path, log_every=50):
    cache_dir.mkdir(parents=True, exist_ok=True)
    size = cfg["data"]["image_size"]
    for i, (_, row) in enumerate(manifest.iterrows()):
        f = cache_dir / f"{row['id']}.npz"
        if f.exists():
            continue
        img, _ = standardize(load_rgb(processed_root / row["path"]), size)
        t0 = time.perf_counter()
        out = extractor.extract_image(img)
        dt = time.perf_counter() - t0
        cov = _coverage(row, out["coords"], size, processed_root)
        np.savez_compressed(f, views=out["views"].astype(np.float16), patches=out["patches"].astype(np.float16),
                            coords=out["coords"], cov=cov, time_s=np.float32(dt))
        if (i + 1) % log_every == 0:
            print(f"  extracted {i + 1}/{len(manifest)}")


def load_features(manifest, cache_dir: Path):
    V, Pt, C, T = [], [], [], []
    coords = None
    for _, row in manifest.iterrows():
        z = np.load(cache_dir / f"{row['id']}.npz")
        V.append(z["views"].astype(np.float32)); Pt.append(z["patches"].astype(np.float32))
        C.append(z["cov"]); T.append(float(z["time_s"])); coords = z["coords"]
    return {"views": np.stack(V), "patches": np.stack(Pt), "cov": np.stack(C), "coords": coords, "time_s": np.array(T)}
