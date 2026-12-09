
"""Model bundle: all trained components + save/load."""
from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np

from .utils import CLASS_NAMES, read_json, write_json
from .global_detection import baseline_input, global_embed
from .local_detection import predict_patch_probs
from .multiscale_analysis import patch_stats


class ModelBundle:
    FILES = {
        "baseline": "global_classifier/baseline_fingerprint_svm.joblib",
        "global_tf": "global_classifier/global_descriptor_pca.joblib",
        "global3": "global_classifier/global_only_3class.joblib",
        "patch_clf": "local_classifier/patch_artifact_classifier.joblib",
        "final": "final_model/final_3class_fusion.joblib",
    }

    def __init__(self, **kw):
        self.baseline = None
        self.global_tf = None
        self.global3 = None
        self.patch_clf = None
        self.final = None
        self.probe = None
        self.spectral_ref = {}
        self.meta = {}
        self.__dict__.update(kw)

    @property
    def tau(self):
        return float(self.meta.get("uncertainty_threshold", 0.5))

    def predict_features(self, views, patches):
        G = global_embed(self.global_tf, views)
        pp = predict_patch_probs(self.patch_clf, patches)
        st = patch_stats(pp)

        global_probs = self.global3.predict_proba(G)
        fusion_probs = self.final.predict_proba(np.hstack([G, st]))

        selected_head = self.meta.get("prediction_head", "fusion")
        if selected_head == "global":
            selected_probs = global_probs
        else:
            selected_probs = fusion_probs

        return {
            "probs": selected_probs,
            "global_probs": global_probs,
            "fusion_probs": fusion_probs,
            "patch_probs": pp,
            "stats": st,
            "baseline_p_ai": self.baseline.predict_proba(
                baseline_input(views)
            )[:, 1],
        }

    def save(self, models_dir):
        d = Path(models_dir)
        for k, rel in self.FILES.items():
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(getattr(self, k), d / rel)

        np.savez(d / "final_model" / "linear_probe.npz", **self.probe)
        write_json(
            self.spectral_ref,
            d / "final_model" / "spectral_reference.json"
        )
        write_json(
            {**self.meta, "class_names": CLASS_NAMES},
            d / "final_model" / "pipeline.json"
        )

    @classmethod
    def load(cls, models_dir):
        d = Path(models_dir)
        b = cls()

        for k, rel in cls.FILES.items():
            setattr(b, k, joblib.load(d / rel))

        z = np.load(d / "final_model" / "linear_probe.npz")
        b.probe = {k: z[k] for k in z.files}
        b.spectral_ref = read_json(
            d / "final_model" / "spectral_reference.json", {}
        )
        b.meta = read_json(
            d / "final_model" / "pipeline.json", {}
        )
        return b


def choose_threshold(probs, y, target_acc, min_cov, default):
    """Choose a confidence threshold using validation predictions."""
    conf = probs.max(1)
    pred = probs.argmax(1)

    for tau in np.arange(0.40, 0.96, 0.01):
        keep = conf >= tau
        if (
            keep.mean() >= min_cov
            and keep.any()
            and (pred[keep] == y[keep]).mean() >= target_acc
        ):
            return (
                float(round(tau, 2)),
                float(keep.mean()),
                float((pred[keep] == y[keep]).mean()),
            )

    keep = conf >= default
    retained_acc = (
        float((pred[keep] == y[keep]).mean()) if keep.any() else 0.0
    )
    return float(default), float(keep.mean()), retained_acc
