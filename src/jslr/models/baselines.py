"""Quick scikit-learn baselines on flattened, resampled clips (for soft runs before the real models).

Every model sees: standardise -> PCA (fitted on the training set only) -> classifier. No temporal
modelling and no DTW; these only tell us whether the features carry sign information at all, and give a
floor for the GRU, Transformer and Conformer baselines of week 2 and 3.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def flatten(X: np.ndarray) -> np.ndarray:
    """(N, T, D) clips -> (N, T * D) vectors."""
    return X.reshape(len(X), -1)


def make_model(kind: str, n_components: int = 128, seed: int = 0):
    """Pipeline for 'logreg', 'knn' or 'mlp'."""
    clf = {
        "logreg": LogisticRegression(max_iter=300),
        "knn": KNeighborsClassifier(n_neighbors=5, metric="cosine", weights="distance"),
        "mlp": MLPClassifier(hidden_layer_sizes=(512,), early_stopping=True, max_iter=80, random_state=seed),
    }[kind]
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=seed)
    return make_pipeline(StandardScaler(), pca, clf)


def top_k_accuracy(proba: np.ndarray, classes: np.ndarray, y: np.ndarray, k: int = 5) -> float:
    """Share of samples whose true class is among the k highest-probability classes."""
    top = classes[np.argsort(-proba, axis=1)[:, :k]]
    return float((top == y[:, None]).any(axis=1).mean())


def evaluate(kind: str, Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, yte: np.ndarray,
             n_components: int = 128, seed: int = 0) -> dict:
    """Fit on (Xtr, ytr), score on (Xte, yte). Inputs are flattened (N, features) arrays."""
    t0 = time.time()
    model = make_model(kind, n_components, seed).fit(Xtr, ytr)
    proba = model.predict_proba(Xte)
    classes = model.classes_
    pred = classes[proba.argmax(axis=1)]
    return {"model": kind, "top1": float((pred == yte).mean()), "top5": top_k_accuracy(proba, classes, yte),
            "train": len(ytr), "test": len(yte), "seconds": round(time.time() - t0, 1),
            "pred": pred}
