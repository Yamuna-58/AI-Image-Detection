"""Shared helpers: config, seeds, constants, IO."""
from __future__ import annotations
import hashlib, json, random
from pathlib import Path
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["REAL", "AI-SYNTHETIC", "AI-EDITED/MIXED"]
LABELS = ["real", "ai_synthetic", "ai_mixed"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Layout of the 3584-D multi-scale descriptor = GAP(layer2) | GAP(layer3) | GAP(layer4)
FINE, MID, GLOBAL = slice(0, 512), slice(512, 1536), slice(1536, 3584)
FEAT_DIM = 3584


def load_config(root=None, path=None):
    root = Path(root or PROJECT_ROOT)
    with open(path or (root / "config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = str(root)
    return cfg


def P(cfg, key) -> Path:
    return Path(cfg["_root"]) / cfg["paths"][key]


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def md5_file(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_images(folder: Path):
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT)


def write_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def read_json(path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)
