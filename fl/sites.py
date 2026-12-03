"""Simulated hospitals: who holds which items, under which acquisition shift."""

from __future__ import annotations

import numpy as np

from fl.align import unit


def kmeans(X: np.ndarray, k: int, rng: np.random.Generator, iters: int = 50, w: np.ndarray | None = None):
    """Weighted k-means++ / Lloyd in numpy. Returns (centroids, labels)."""
    X = np.asarray(X, dtype=np.float64)
    w = np.ones(len(X)) if w is None else np.asarray(w, dtype=np.float64)
    k = min(k, len(X))
    C = [X[rng.choice(len(X), p=w / w.sum())]]
    d2 = ((X - C[0]) ** 2).sum(1)
    for _ in range(1, k):
        p = w * d2
        C.append(X[rng.choice(len(X), p=p / p.sum())] if p.sum() > 0 else X[rng.integers(len(X))])
        d2 = np.minimum(d2, ((X - C[-1]) ** 2).sum(1))
    C = np.stack(C)
    for _ in range(iters):
        lab = (-2 * X @ C.T + (C**2).sum(1)).argmin(1)
        newC = np.stack([np.average(X[lab == c], 0, w[lab == c]) if (lab == c).any() else C[c] for c in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    lab = (-2 * X @ C.T + (C**2).sum(1)).argmin(1)
    return C, lab


def topics(T: np.ndarray, n_topics: int, seed: int = 0) -> np.ndarray:
    """Pseudo-topics of every item from its text embedding (stand-in for a class label)."""
    _, lab = kmeans(unit(T - T.mean(0)), n_topics, np.random.default_rng(seed))
    return lab


def assign_sites(topic: np.ndarray, split: np.ndarray, K: int, alpha: float, seed: int = 0) -> np.ndarray:
    """Site of every train/test item: per topic, sites draw Dirichlet(alpha) shares (label skew).

    The same shares split the train, validation and test items of a topic, so each site's held-out
    items follow its own topic mix. ``alpha = inf`` gives IID sites.
    """
    rng = np.random.default_rng(seed)
    site = np.full(len(topic), -1)
    for t in np.unique(topic):
        p = np.full(K, 1 / K) if not np.isfinite(alpha) else rng.dirichlet(np.full(K, alpha))
        for part in ("train", "val", "test"):
            idx = np.flatnonzero((topic == t) & (split == part))
            site[idx] = rng.choice(K, size=len(idx), p=p)
    return site


def affine_shifts(d: int, K: int, strength: float, seed: int = 0):
    """A random acquisition shift ``a -> a @ A_k + b_k`` per site (site 0 is left unshifted).

    ``A_k = I + strength * G / sqrt(d)`` with a general (non-symmetric) Gaussian ``G``, so neither
    local ZCA nor Gaussian OT can undo it exactly; ``b_k`` has the same relative size.
    """
    rng = np.random.default_rng(seed)
    out = [(np.eye(d), np.zeros(d))]
    for _ in range(1, K):
        A = np.eye(d) + strength * rng.normal(size=(d, d)) / np.sqrt(d)
        b = strength * rng.normal(size=d)
        out.append((A, b))
    return out
