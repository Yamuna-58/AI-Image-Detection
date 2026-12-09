"""Global branch: (a) base-paper-inspired baseline, (b) proposed multi-scale multi-view global descriptor."""
from __future__ import annotations
import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from .utils import GLOBAL
from .multiscale_analysis import global_descriptor


def baseline_input(views: np.ndarray) -> np.ndarray:
    """Base paper: 2048-D GAP fingerprint (layer4) of the NATIVE centre 224x224 patch (view 0), single view."""
    return views[:, 0, GLOBAL]


def fit_baseline(views, y_binary, C=10.0, seed=0):
    clf = Pipeline([("sc", StandardScaler()), ("svm", SVC(kernel="rbf", C=C, gamma="scale", probability=True, random_state=seed))])
    return clf.fit(baseline_input(views), y_binary)


def fit_global_transform(views, n_components, seed=0):
    X = global_descriptor(views)
    n = min(n_components, X.shape[0] - 1, X.shape[1])
    return Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=n, random_state=seed))]).fit(X)


def global_embed(tf, views):
    return tf.transform(global_descriptor(views))
