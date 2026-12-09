"""Inference on ANY new image using the saved models (no retraining)."""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np
from .utils import load_config, P, CLASS_NAMES
from .preprocessing import load_rgb, standardize
from .classifier import ModelBundle
from .multiscale_analysis import pixel_map
from .local_detection import boxes_from_map
from . import explainability as X


def _positions(n_pix, size, max_tiles):
    k = min(max_tiles, int(np.ceil(n_pix / size)))
    return [0] if k == 1 else [int(round(v)) for v in np.linspace(0, n_pix - size, k)]


class Detector:
    def __init__(self, root=None, device=None, extractor=None):
        self.cfg = load_config(root)
        self.bundle = ModelBundle.load(P(self.cfg, "models"))
        if extractor is None:
            from .feature_extraction import ResNetMultiScale
            extractor = ResNetMultiScale(self.cfg, device)
        self.ext = extractor
        trained_with = self.bundle.meta.get("weights_source")
        if trained_with and trained_with != self.ext.weights_source:
            raise RuntimeError(
                f"Models were trained with '{trained_with}' backbone weights "
                f"but '{self.ext.weights_source}' are loaded. "
                "Features would not match. Fix backbone.weights / the "
                "QUFVD checkpoint path and retry."
            )

    def predict(self, image, explain=True):
        t0 = time.perf_counter()
        cfg, d = self.cfg, self.cfg["data"]
        size = d["image_size"]

        img = (
            load_rgb(image)
            if isinstance(image, (str, Path))
            else np.asarray(image.convert("RGB"))
            if hasattr(image, "convert")
            else image
        )

        flags = []
        if min(img.shape[:2]) < size:
            flags.append(
                f"Note: the image is smaller than {size}px on one side "
                "and was up-scaled; treat this result with extra caution."
            )

        H0, W0 = img.shape[:2]
        if min(H0, W0) < size:
            img, _ = standardize(img, size)

        H, W = img.shape[:2]
        ys = _positions(H, size, cfg["inference"]["max_tiles_per_axis"])
        xs = _positions(W, size, cfg["inference"]["max_tiles_per_axis"])

        tile_res, cnt = [], np.zeros((H, W), np.float32)
        cam_acc = np.zeros((H, W), np.float32)
        cam_cnt = np.zeros((H, W), np.float32)

        probs_l, st_l, contrib_l, spec_l = [], [], [], []
        pp_all, pc_all = [], []

        for y in ys:
            for x in xs:
                tile = np.ascontiguousarray(img[y:y + size, x:x + size])
                f = self.ext.extract_image(tile)
                out = self.bundle.predict_features(
                    f["views"][None], f["patches"][None]
                )

                probs_l.append(out["probs"][0])
                st_l.append(out["stats"][0])

                pp = out["patch_probs"][0]
                c = f["coords"]
                pp_all.append(pp)
                pc_all.append(c + np.array([x, y, x, y]))

                tile_res.append({
                    "x": x,
                    "y": y,
                    "probs": out["probs"][0].tolist()
                })

                spec_l.append(X.spectral_stats(tile))
                contrib_l.append(
                    X.scale_contribution(f["views"][0], self.bundle.probe)
                )

                if explain and hasattr(self.ext, "torch"):
                    p_ai = out["probs"][0][1] + out["probs"][0][2]
                    cam, _ = X.gradcam(
                        self.ext,
                        np.ascontiguousarray(tile[16:16 + 224, 16:16 + 224])
                        if size >= 240 else tile,
                        self.bundle.probe,
                        1.0 if p_ai >= 0.5 else -1.0
                    )
                    o = (size - cam.shape[0]) // 2
                    cam_acc[
                        y + o:y + o + cam.shape[0],
                        x + o:x + o + cam.shape[1]
                    ] += cam
                    cam_cnt[
                        y + o:y + o + cam.shape[0],
                        x + o:x + o + cam.shape[1]
                    ] += 1

        probs = np.mean(probs_l, axis=0)
        stats = np.mean(st_l, axis=0)

        pmap = pixel_map(
            np.concatenate(pp_all),
            np.concatenate(pc_all),
            H,
            W
        )

        conf = float(probs.max())
        k = int(probs.argmax())

        uncertain = conf < self.bundle.tau
        label = "UNCERTAIN" if uncertain else CLASS_NAMES[k]

        # Safety guard for disagreement between REAL prediction
        # and strong local AI evidence. These thresholds are provisional.
        if label == "REAL" and stats[0] >= 0.90 and stats[5] >= 0.30:
            uncertain = True
            label = "UNCERTAIN"
            flags.append(
                "Strong local AI evidence conflicts with the REAL prediction; "
                "the result is marked UNCERTAIN."
            )

        boxes = (
            boxes_from_map(
                pmap,
                cfg["inference"]["box_threshold"],
                cfg["inference"]["min_box_area_px"]
            )
            if label == "AI-EDITED/MIXED" else []
        )

        if len(tile_res) > 1:
            flags.append(
                f"Large image: analysed {len(tile_res)} native-resolution "
                f"{size}x{size} tiles and averaged their class probabilities; "
                "a small edit inside one tile can be diluted."
            )

        allp = np.concatenate(pp_all)
        spec = {
            key: float(np.mean([s[key] for s in spec_l]))
            for key in spec_l[0]
        }
        contrib = {
            key: float(np.mean([c[key] for c in contrib_l]))
            for key in contrib_l[0]
        }

        expl = X.build_explanation(
            label,
            probs,
            stats,
            len(allp),
            int((allp > 0.5).sum()),
            contrib,
            X.compare_to_reference(spec, self.bundle.spectral_ref),
            flags,
            boxes
        )

        cam_map = (
            np.where(
                cam_cnt > 0,
                cam_acc / np.maximum(cam_cnt, 1),
                np.nan
            )
            if cam_cnt.any() else None
        )

        return {
            "label": label,
            "top_class": CLASS_NAMES[k],
            "confidence": conf,
            "uncertain": bool(uncertain),
            "probs": dict(zip(CLASS_NAMES, probs.tolist())),
            "time_s": time.perf_counter() - t0,
            "image": img,
            "patch_map": pmap,
            "gradcam": cam_map,
            "boxes": boxes,
            "tiles": tile_res,
            "spectral": spec,
            "scale_contribution": contrib,
            "explanation": expl,
            "flags": flags,
            "threshold": self.bundle.tau
        }


def cnt_cov(pmap):
    return float((~np.isnan(pmap)).mean())