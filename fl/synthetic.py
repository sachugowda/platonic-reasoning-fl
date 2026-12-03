"""A synthetic world for testing: one latent state, an anchor and a text encoder that both see it.

    python -m fl.synthetic out.npz      # writes a features file in the format of fl.extract

The anchor sees the state through a random linear map plus its own nuisance; the text sees it through
another map plus its own nuisance (Theorem 1's world model with Gaussian states). Variants ``shift<i>``
are acquisition shifts of the clean anchor: a symmetric positive linear part plus an offset, i.e. the
kind of shift that Gaussian optimal transport undoes.
"""

from __future__ import annotations

import sys

import numpy as np


def make(n_items=6000, r=24, d=96, k=64, nuisance=0.5, text_noise=0.3, n_shift=4, shift=0.6, seed=0,
         n_clusters=30):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(n_clusters, r)) * 2.0
    lab = rng.integers(n_clusters, size=n_items)
    z = centres[lab] + rng.normal(size=(n_items, r))  # clustered states (topics)
    G, H = rng.normal(size=(r, d)), rng.normal(size=(r, k))
    a = z @ G / np.sqrt(r) + nuisance * rng.normal(size=(n_items, d))
    t = z @ H / np.sqrt(r) + text_noise * rng.normal(size=(n_items, k))
    split = np.array(["train"] * n_items, dtype="<U5")
    perm = rng.permutation(n_items)
    split[perm[:1000]] = "test"
    split[perm[1000:1300]] = "val"
    out = {"anchor__clean": a.astype(np.float32), "text": t.astype(np.float32), "split": split}
    for i in range(n_shift):
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        P = (Q * np.exp(shift * rng.normal(size=d))) @ Q.T  # symmetric positive
        b = shift * rng.normal(size=d)
        out[f"anchor__shift{i}"] = (a @ P + b).astype(np.float32)
    return out


if __name__ == "__main__":
    np.savez_compressed(sys.argv[1], **make())
    print("wrote", sys.argv[1])
