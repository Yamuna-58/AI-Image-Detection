"""Local branch: patch-level artifact classifier supervised by ground-truth masks."""
from __future__ import annotations
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def patch_targets(cov, thr):
    """cov (N,P) AI-coverage of each patch -> y (N,P) in {0,1,-1(ignore)}."""
    y = np.full(cov.shape, -1, np.int8)
    y[cov >= thr["ai"]] = 1
    y[cov <= thr["real"]] = 0
    return y


def _make(n_components, seed):
    return Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=n_components, random_state=seed)),
                     ("lr", LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000, random_state=seed))])


def fit_patch_classifier(patches, y, n_components, seed=0):
    X = patches.reshape(-1, patches.shape[-1]); t = y.reshape(-1); keep = t >= 0
    n = min(n_components, keep.sum() - 1, X.shape[1])
    return _make(n, seed).fit(X[keep], t[keep])


def predict_patch_probs(clf, patches):
    N, Pn, D = patches.shape
    return clf.predict_proba(patches.reshape(-1, D))[:, 1].reshape(N, Pn).astype(np.float32)


def oof_patch_probs(patches, y, n_components, folds, seed=0):
    """Out-of-fold patch probabilities (grouped by image) so the final classifier is not trained on over-fitted local scores."""
    N, Pn, D = patches.shape
    out = np.zeros((N, Pn), np.float32)
    for tr, te in GroupKFold(n_splits=min(folds, N)).split(np.arange(N), groups=np.arange(N)):
        clf = fit_patch_classifier(patches[tr], y[tr], n_components, seed)
        out[te] = predict_patch_probs(clf, patches[te])
    return out


def boxes_from_map(pmap, thr=0.5, min_area=400):
    """Connected regions of the pixel-level patch-probability map above thr -> (x0,y0,x1,y1,mean_prob)."""
    import cv2
    m = np.nan_to_num(pmap, nan=0.0)
    binm = (m >= thr).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binm, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a >= min_area:
            out.append((int(x), int(y), int(x + w), int(y + h), float(m[lab == i].mean())))
    return out
