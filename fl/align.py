"""Linear alignment of a frozen anchor into a text space, written in sufficient statistics.

Everything here is closed-form numpy (float64), so the federated experiments run on a CPU once the
features are extracted. Notation follows the paper: ``a`` is an anchor feature (source modality),
``t`` a text embedding (target modality). Maps act on row vectors: ``z = a_tilde @ B``.
"""

from __future__ import annotations

import numpy as np

# ----------------------------------------------------------------------------------------------
# Moments: the only thing a site ever sends about its unlabeled data.
# ----------------------------------------------------------------------------------------------


def moments(X: np.ndarray) -> dict:
    """First and second raw moments of the rows of ``X`` (count, sum, sum of outer products)."""
    X = np.asarray(X, dtype=np.float64)
    return {"n": len(X), "s": X.sum(0), "ss": X.T @ X}


def merge(ms: list[dict]) -> dict:
    """Sum of moments, i.e. what secure aggregation returns to the server."""
    return {"n": sum(m["n"] for m in ms), "s": sum(m["s"] for m in ms), "ss": sum(m["ss"] for m in ms)}


def mean_cov(m: dict) -> tuple[np.ndarray, np.ndarray]:
    mu = m["s"] / m["n"]
    C = m["ss"] / m["n"] - np.outer(mu, mu)
    return mu, (C + C.T) / 2


def _sym_pow(C: np.ndarray, p: float, shrink: float) -> np.ndarray:
    """``(C + shrink * mean_eig * I) ** p`` for a symmetric PSD ``C``."""
    lam, V = np.linalg.eigh((C + C.T) / 2)
    lam = np.clip(lam, 0, None)
    lam = lam + shrink * lam.mean()
    return (V * lam**p) @ V.T


class Affine:
    """``x -> (x - mu_in) @ W + mu_out``."""

    def __init__(self, mu_in: np.ndarray, W: np.ndarray, mu_out: np.ndarray | float = 0.0):
        self.mu_in, self.W, self.mu_out = mu_in, W, mu_out

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=np.float64) - self.mu_in) @ self.W + self.mu_out

    def then(self, other: "Affine") -> "Affine":
        """``other(self(x))`` as one affine map."""
        return Affine(self.mu_in, self.W @ other.W, (self.mu_out - other.mu_in) @ other.W + other.mu_out)


def whitener(m: dict, shrink: float = 0.05) -> Affine:
    """Symmetric (ZCA) whitening ``(x - mu) (C + shrink I)^(-1/2)``.

    ZCA is the whitening closest to the identity. That matters once sites whiten locally: any two
    whitenings of the same data differ by a rotation, and ZCA picks the one that moves least.
    """
    mu, C = mean_cov(m)
    return Affine(mu, _sym_pow(C, -0.5, shrink))


def standardizer(m: dict) -> Affine:
    """Per-dimension standardisation (the paper's ``(a - mu_a) / sd_a``)."""
    mu, C = mean_cov(m)
    return Affine(mu, np.diag(1 / np.sqrt(np.clip(np.diag(C), 1e-12, None))))


def centerer(m: dict) -> Affine:
    mu, _ = mean_cov(m)
    return Affine(mu, np.eye(len(mu)))


def gaussian_ot(m_site: dict, m_ref: dict, shrink: float = 0.05) -> Affine:
    """Optimal-transport (Monge) map from the site's Gaussian to the reference Gaussian.

    ``T = C_s^{-1/2} (C_s^{1/2} C_r C_s^{1/2})^{1/2} C_s^{-1/2}`` is the symmetric positive map of
    least displacement, so ``x -> (x - mu_s) T + mu_r`` carries the site's features into the
    reference's frame. It undoes a site shift exactly when that shift is affine with a symmetric
    positive linear part, which plain local ZCA does not (it leaves a site-specific rotation).
    """
    mu_s, C_s = mean_cov(m_site)
    mu_r, C_r = mean_cov(m_ref)
    d = len(C_s)
    C_s = C_s + shrink * np.trace(C_s) / d * np.eye(d)
    C_r = C_r + shrink * np.trace(C_r) / d * np.eye(d)
    Cs_h, Cs_ih = _sym_pow(C_s, 0.5, 0.0), _sym_pow(C_s, -0.5, 0.0)
    T = Cs_ih @ _sym_pow(Cs_h @ C_r @ Cs_h, 0.5, 0.0) @ Cs_ih
    return Affine(mu_s, T, mu_r)


# ----------------------------------------------------------------------------------------------
# Maps from paired statistics.
# ----------------------------------------------------------------------------------------------


def unit(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def cross(A: np.ndarray, T: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Sum of outer products ``sum_i a_i t_i^T`` over pairs (rows of A and T), the pair statistic.

    With ``normalize`` every pair contributes unit-norm vectors, which bounds its Frobenius norm by 1
    (the DP sensitivity) and matches the cosine geometry of retrieval.
    """
    if normalize:
        A, T = unit(A), unit(T)
    return A.T @ T


def polar(M: np.ndarray) -> np.ndarray:
    """Orthogonal polar factor of ``M`` (the Procrustes rotation maximising tr(Q^T M))."""
    if not np.all(np.isfinite(M)):
        raise FloatingPointError("cross-moment has non-finite entries")
    try:
        U, _, Vt = np.linalg.svd(M, full_matrices=False)
    except np.linalg.LinAlgError:  # LAPACK's gesdd occasionally fails to converge; gesvd is slower but robust
        import scipy.linalg
        U, _, Vt = scipy.linalg.svd(M, full_matrices=False, lapack_driver="gesvd")
    return U @ Vt


def map_from_cross(M: np.ndarray, kind: str = "cov") -> np.ndarray:
    """The map ``B`` from a (pooled) cross-moment ``M`` of *whitened* anchor features and text.

    ``cov``: B = M, the least-squares map when the anchor covariance is known to be I (it was
    whitened on abundant unlabeled data, assumption A5), i.e. Theorem 3(ii)'s rotation followed by
    its scaling. ``rot``: the rotation alone (polar factor).
    """
    if kind == "cov":
        return M
    if kind == "rot":
        return polar(M)
    raise ValueError(kind)


def ridge(XtX: np.ndarray, XtY: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """Ridge map from pair statistics only (the one-shot sufficient-statistic baseline)."""
    d = len(XtX)
    reg = lam * (np.trace(XtX) / d + 1e-12)
    return np.linalg.solve(XtX + reg * np.eye(d), XtY)


# ----------------------------------------------------------------------------------------------
# Differential privacy (Gaussian mechanism on a sum whose per-record contribution is bounded).
# ----------------------------------------------------------------------------------------------


def gaussian_sigma(eps: float, delta: float, sensitivity: float = 1.0) -> float:
    if eps is None or not np.isfinite(eps):
        return 0.0
    return sensitivity * np.sqrt(2 * np.log(1.25 / delta)) / eps


def privatize(S: np.ndarray, sigma: float, rng: np.random.Generator, symmetric: bool = False) -> np.ndarray:
    if sigma <= 0:
        return S
    N = rng.normal(0, sigma, S.shape)
    if symmetric:
        N = np.triu(N) + np.triu(N, 1).T
    return S + N


# ----------------------------------------------------------------------------------------------
# Evaluation: retrieval between mapped anchor features and texts.
# ----------------------------------------------------------------------------------------------


def retrieval(Z: np.ndarray, Tc: np.ndarray, gt: np.ndarray, ks=(1, 5, 10)) -> dict:
    """Recall@k of the correct text ``gt[i]`` among candidates ``Tc`` for query ``Z[i]`` (cosine),
    in both directions (texts that are the gt of several queries count once, as in the paper)."""
    # Identical candidate texts (e.g. the many word-for-word "normal" reports in IU X-ray) have
    # identical embeddings; collapse them so retrieving an identical copy of the gt counts as a hit
    # instead of a tie that counts against the query. No effect when all texts are distinct.
    _, grp, inv = np.unique(np.round(Tc, 6), axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    Tc, gt = Tc[grp], inv[np.asarray(gt)]
    S = unit(Z) @ unit(Tc).T
    # ties count against the query (pessimistic rank), so a degenerate map (e.g. all zeros) scores 0
    rank_i2t = (S >= S[np.arange(len(Z)), gt][:, None]).sum(1) - 1
    out = {f"i2t_R@{k}": float((rank_i2t < k).mean()) for k in ks}
    # text -> input: for each distinct text that is someone's gt, the best rank of any of its inputs
    cols = np.unique(gt)
    St = S[:, cols].T
    best = np.array([St[j, gt == c].max() for j, c in enumerate(cols)])
    rank_t2i = (St > best[:, None]).sum(1) + ((St == best[:, None]) & (gt[None, :] != cols[:, None])).sum(1)
    out |= {f"t2i_R@{k}": float((rank_t2i < k).mean()) for k in ks}
    return out


def mutual_knn(A: np.ndarray, T: np.ndarray, k: int = 10) -> float:
    """Mutual k-NN alignment of two representations of the same items (no map fitted)."""
    def knn(X):
        X = unit(X - X.mean(0))
        S = X @ X.T
        np.fill_diagonal(S, -np.inf)
        return np.argsort(-S, 1)[:, :k]
    ka, kt = knn(A), knn(T)
    return float(np.mean([len(set(a) & set(t)) / k for a, t in zip(ka, kt)]))
