"""Federated alignment of a frozen anchor into a text space: FedPlato and its baselines.

A *site* holds, for its items: anchor features (unlabeled pool) and a few (anchor, text) pairs. The
server holds the public text corpus. Every method returns a ``Fitted``: how each site transforms its
anchor features, the map ``B`` (or one per site), and how texts are transformed, so that a site's
input is read as ``site_tf[k](a) @ B`` and compared by cosine with ``text_tf(t)``.

What crosses the network, per method (all sums go through secure aggregation):
- ``paper-rot`` / ``ridge``: pair statistics only (``ridge`` = one-shot sufficient-statistic ridge).
- ``rotavg``: one rotation per site, averaged by the server (FedAvg of rotations).
- ``fedplato-*``: anchor moments of the unlabeled pool (round 1), and one d x k pair cross-moment per
  site (round 2), with Gaussian DP noise on the pair statistics.
- ``local``: nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fl import align
from fl.align import Affine
from fl.sites import kmeans


@dataclass
class Site:
    A_pool: np.ndarray  # unlabeled anchor features of the site (as acquired, i.e. shifted)
    A_pairs: np.ndarray  # anchor features of the site's labeled pairs
    T_pairs: np.ndarray  # text embeddings of their reports/captions


@dataclass
class Fitted:
    site_tf: list  # one Affine per site
    B: np.ndarray | list  # one map, or one per site
    text_tf: Affine

    def read(self, k: int, A: np.ndarray) -> np.ndarray:
        B = self.B[k] if isinstance(self.B, list) else self.B
        return self.site_tf[k](A) @ B


def _dp(eps, delta):
    return align.gaussian_sigma(eps, delta, 1.0)


def fit(method: str, sites: list[Site], m_corpus: dict, eps=np.inf, delta=1e-5, rng=None,
        shrink=1.0, ridge_lam=1.0, kind="rot", corpus=None, anchor_weight=1.0, n_clusters=64,
        rounds=10, ot_reg=0.05, lr=1.0, sgd_rounds=100, local_steps=5, prox_mu=0.1) -> Fitted:
    rng = rng or np.random.default_rng(0)
    K = len(sites)
    sigma = _dp(eps, delta)
    m_sites = [align.moments(s.A_pool) for s in sites]
    m_all = align.merge(m_sites)

    if method == "paper-rot":
        # the paper's map: centre both sides, one rotation on the pooled pairs (no whitening)
        a_tf, t_tf = align.centerer(m_all), align.centerer(m_corpus)
        M = sum(align.privatize(align.cross(a_tf(s.A_pairs), t_tf(s.T_pairs)), sigma, rng) for s in sites)
        return Fitted([a_tf] * K, align.polar(M), t_tf)

    if method == "ridge":
        # one-shot ridge from pair sufficient statistics (X^T X and X^T Y over pairs only)
        a_tf, t_tf = align.standardizer(m_all), align.centerer(m_corpus)
        XtX = XtY = 0
        for s in sites:
            X, Y = align.unit(a_tf(s.A_pairs)), align.unit(t_tf(s.T_pairs))
            XtX = XtX + align.privatize(X.T @ X, sigma, rng, symmetric=True)
            XtY = XtY + align.privatize(X.T @ Y, sigma, rng)
        return Fitted([a_tf] * K, align.ridge(XtX, XtY, ridge_lam), t_tf)

    t_tf = align.whitener(m_corpus, shrink)

    if method in ("fedavg", "fedprox"):
        # the standard FL recipe: a linear map trained by SGD on each site's pairs, averaged every round
        t_tf = align.whitener(m_corpus, shrink)
        a_tf = align.whitener(m_all, shrink)
        if corpus is None:
            raise ValueError("fedavg/fedprox need the public text corpus for negatives")
        neg = t_tf(corpus[rng.choice(len(corpus), min(256, len(corpus)), replace=False)])
        B = sgd_map([(a_tf(s.A_pairs), t_tf(s.T_pairs)) for s in sites], neg, lr=lr, rounds=sgd_rounds,
                    local_steps=local_steps, mu=prox_mu if method == "fedprox" else 0.0, rng=rng)
        return Fitted([a_tf] * K, B, t_tf)

    if method == "fed-sotalign":
        # federated SOTAlign: a linear teacher from the pooled pairs (one secure sum, as ours without
        # anchors), then FedAvg fine-tuning of the map with a pair loss plus a KL-of-OT-plans term on
        # each site's unpaired anchors against public texts (Ndiaye et al. 2026, arXiv 2602.23353)
        if corpus is None:
            raise ValueError("fed-sotalign needs the public text corpus")
        a_tf = align.whitener(m_all, shrink)
        M = sum(align.privatize(align.cross(a_tf(s.A_pairs), t_tf(s.T_pairs)), sigma, rng) for s in sites)
        R = align.polar(M)
        Tc = t_tf(corpus)
        neg = Tc[rng.choice(len(Tc), min(256, len(Tc)), replace=False)]
        B = sot_map([(a_tf(s.A_pairs), t_tf(s.T_pairs), a_tf(s.A_pool)) for s in sites], R, neg, Tc,
                    alpha=anchor_weight, lr=lr, rounds=sgd_rounds, local_steps=local_steps, rng=rng)
        return Fitted([a_tf] * K, B, t_tf)

    base = method.removesuffix("+anchor")
    anchored = base != method
    if method in ("fedplato-global", "rotavg") or base in ("fedplato-global", "central"):
        a_tfs = [align.whitener(m_all, shrink)] * K
    elif method in ("fedplato-zca", "local"):
        a_tfs = [align.whitener(m, shrink) for m in m_sites]
    elif method == "fedplato-std":
        stds = [align.standardizer(m) for m in m_sites]
        m2 = align.merge([align.moments(f(s.A_pool)) for f, s in zip(stds, sites)])  # round 2
        g = align.whitener(m2, shrink)
        a_tfs = [f.then(g) for f in stds]
    elif base == "fedplato-ot":
        g = align.whitener(m_all, shrink)
        a_tfs = [align.gaussian_ot(m, m_all, shrink).then(g) for m in m_sites]
    else:
        raise ValueError(method)

    Ms = [align.privatize(align.cross(f(s.A_pairs), t_tf(s.T_pairs)), sigma, rng) for f, s in zip(a_tfs, sites)]
    if method == "local":
        return Fitted(a_tfs, [align.map_from_cross(M, kind) for M in Ms], t_tf)
    if method == "rotavg":
        return Fitted(a_tfs, align.polar(sum(align.polar(M) for M in Ms) / K), t_tf)
    if anchored:
        if corpus is None:
            raise ValueError("anchored methods need the public text corpus")
        feats = [f(s.A_pool) for f, s in zip(a_tfs, sites)]
        if base == "central":  # non-private upper bound: centroids of the pooled data
            feats = [np.concatenate(feats)]
        B = anchored_map(sum(Ms), feats, t_tf(corpus),
                         n_pairs=sum(len(s.A_pairs) for s in sites), weight=anchor_weight, n_clusters=n_clusters,
                         rounds=rounds, reg=ot_reg, kind=kind, rng=rng)
        return Fitted(a_tfs, B, t_tf)
    return Fitted(a_tfs, align.map_from_cross(sum(Ms), kind), t_tf)


METHODS = ["local", "paper-rot", "ridge", "rotavg", "fedavg", "fedprox", "fed-sotalign", "fedplato-global",
           "fedplato-zca", "fedplato-std", "fedplato-ot", "fedplato-global+anchor", "fedplato-ot+anchor",
           "central+anchor"]


# ----------------------------------------------------------------------------------------------
# FedAvg / FedProx baseline: a linear map trained by SGD with a contrastive loss.
# ----------------------------------------------------------------------------------------------


def sgd_map(site_pairs: list[tuple[np.ndarray, np.ndarray]], negatives: np.ndarray, lr: float, rounds: int,
            local_steps: int, mu: float, rng, tau: float = 0.07, wd: float = 1e-4) -> np.ndarray:
    """FedAvg (``mu = 0``) or FedProx (``mu > 0``) on a linear map ``B`` (d x k).

    Each site minimises InfoNCE: its anchors, mapped by ``B``, must pick their own text among the site's
    texts plus a fixed set of public-corpus negatives. Sites take ``local_steps`` gradient steps from
    the global map, then the server averages the local maps weighted by pair count.
    """
    d = site_pairs[0][0].shape[1]
    k = negatives.shape[1]
    B = rng.normal(0, 1 / np.sqrt(d), (d, k))
    data = [(align.unit(A), align.unit(T)) for A, T in site_pairs if len(A)]
    N = align.unit(negatives)
    w = np.array([len(A) for A, _ in data], dtype=float)
    for _ in range(rounds):
        locals_ = []
        for A, T in data:
            Bl = B.copy()
            C = np.concatenate([T, N])
            n = len(A)
            for _ in range(local_steps):
                S = (A @ Bl) @ C.T / tau
                P = np.exp(S - S.max(1, keepdims=True))
                P /= P.sum(1, keepdims=True)
                P[np.arange(n), np.arange(n)] -= 1
                grad = A.T @ (P @ C) / (tau * n) + wd * Bl + mu * (Bl - B)
                Bl -= lr * grad
            locals_.append(Bl)
        B_new = sum(wi * Bl for wi, Bl in zip(w, locals_)) / w.sum()
        if not np.isfinite(B_new).all():
            break  # diverged (learning rate too large): keep the last finite map
        B = B_new
    return B


def sot_map(site_data: list[tuple[np.ndarray, np.ndarray, np.ndarray]], R: np.ndarray, negatives: np.ndarray,
            Tc: np.ndarray, alpha: float, lr: float, rounds: int, local_steps: int, rng, tau: float = 0.07,
            eps: float = 0.05, eps_t: float = 0.05, batch: int = 64, wd: float = 1e-4) -> np.ndarray:
    """Federated SOTAlign on a linear map ``B`` (image -> text), started at the teacher ``R``.

    Local loss = InfoNCE on the site's pairs (public-corpus negatives, as in ``sgd_map``)
    + ``alpha`` * KLOT: on a batch of the site's unpaired anchors and a batch of public texts, the
    entropic OT plan of the student affinities ``K = A B T^T`` is pulled towards the plan of the
    teacher affinities ``K* = A R T^T``. As in SOTAlign (Thm 5.1) the gradient with respect to ``K`` is
    ``(OT_eps(K) - OT_eps_t(K*)) / eps_t``, so no back-propagation through Sinkhorn is needed. Inputs
    are unit vectors, so ``K`` is the cosine affinity while ``B`` stays near a rotation. FedAvg rounds.
    """
    N = align.unit(negatives)
    data = [(align.unit(A), align.unit(T), align.unit(U)) for A, T, U in site_data if len(U)]
    w = np.array([max(len(A), 1) for A, _, _ in data], dtype=float)
    B = R.copy()
    for _ in range(rounds):
        locals_ = []
        for A, T, U in data:
            Bl = B.copy()
            for _ in range(local_steps):
                grad = wd * Bl
                if len(A):
                    C = np.concatenate([T, N])
                    n = len(A)
                    S = (A @ Bl) @ C.T / tau
                    P = np.exp(S - S.max(1, keepdims=True))
                    P /= P.sum(1, keepdims=True)
                    P[np.arange(n), np.arange(n)] -= 1
                    grad = grad + A.T @ (P @ C) / (tau * n)
                if alpha > 0:
                    Ub = U[rng.choice(len(U), min(batch, len(U)), replace=False)]
                    Tb = align.unit(Tc[rng.choice(len(Tc), len(Ub), replace=False)])
                    m = np.full(len(Ub), 1 / len(Ub))
                    Ps = sinkhorn(-(Ub @ Bl) @ Tb.T, m, m, eps, iters=100)
                    Pt = sinkhorn(-(Ub @ R) @ Tb.T, m, m, eps_t, iters=100)
                    G = (Ps / Ps.sum() - Pt / Pt.sum()) / eps_t
                    grad = grad + alpha * Ub.T @ G @ Tb
                Bl -= lr * grad
            locals_.append(Bl)
        B_new = sum(wi * Bl for wi, Bl in zip(w, locals_)) / w.sum()
        if not np.isfinite(B_new).all():
            break
        B = B_new
    return B


# ----------------------------------------------------------------------------------------------
# Anchored alignment from cluster centroids: pseudo-pairs without moving any item.
# ----------------------------------------------------------------------------------------------


def sinkhorn(C: np.ndarray, p: np.ndarray, q: np.ndarray, reg: float, iters: int = 300) -> np.ndarray:
    """Entropic optimal-transport plan between histograms ``p`` and ``q`` for cost ``C``."""
    K = np.exp(-(C - C.min()) / reg)
    u = np.ones_like(p)
    for _ in range(iters):
        v = q / (K.T @ u + 1e-300)
        u = p / (K @ v + 1e-300)
    return u[:, None] * K * v[None]


def kfed(feats: list[np.ndarray], k: int, rng, local_k: int | None = None, refine: int = 5):
    """Federated k-means: local k-means per site, server clusters the weighted centroids, then a few
    Lloyd rounds on per-cluster sums. Returns global centroids and their total masses."""
    Zs = [align.unit(F) for F in feats]
    cents, counts = [], []
    for Z in Zs:
        C, lab = kmeans(Z, min(local_k or k, len(Z)), rng)
        cents.append(C)
        counts.append(np.bincount(lab, minlength=len(C)))
    G, _ = kmeans(np.concatenate(cents), k, rng, w=np.concatenate(counts).astype(float))
    N = np.zeros(len(G))
    for _ in range(refine + 1):
        S, N = np.zeros_like(G), np.zeros(len(G))
        for Z in Zs:
            lab = (-2 * Z @ G.T + (G**2).sum(1)).argmin(1)
            np.add.at(S, lab, Z)
            N += np.bincount(lab, minlength=len(G))
        G = np.where(N[:, None] > 0, S / np.maximum(N, 1)[:, None], G)
    keep = N > 0
    return G[keep], N[keep]


_corpus_cache: dict = {}


def _corpus_clusters(Tc: np.ndarray, k: int, rng, max_n: int = 20000):
    key = (Tc.shape, round(float(Tc[:50].sum()), 6), k)
    if key not in _corpus_cache:
        X = Tc if len(Tc) <= max_n else Tc[np.random.default_rng(0).choice(len(Tc), max_n, replace=False)]
        C, lab = kmeans(align.unit(X), k, np.random.default_rng(0))
        _corpus_cache.clear()
        _corpus_cache[key] = (C, np.bincount(lab, minlength=len(C)).astype(float))
    return _corpus_cache[key]


def anchored_map(M_pairs: np.ndarray, site_feats: list[np.ndarray], Tc: np.ndarray, n_pairs: int, weight: float,
                 n_clusters: int, rounds: int, reg: float, kind: str, rng) -> np.ndarray:
    """Real pairs plus pseudo-pairs between anchor and text *cluster centroids*.

    Sites send only k-means centroids and counts of their (transformed) unlabeled features; the
    server clusters the public text corpus the same way. Starting from the map fitted on the real
    pairs, it alternates: transport the mapped anchor centroids onto the text centroids (entropic
    OT with the clusters' masses as marginals), add the plan as pseudo-pairs to the real pair
    statistic, refit. ``weight`` is the pseudo-pairs' total weight relative to the real pairs.
    """
    Ga, wa = kfed(site_feats, n_clusters, rng)
    Gt, wt = _corpus_clusters(Tc, n_clusters, rng)
    p, q = wa / wa.sum(), wt / wt.sum()
    Ua, Ut = align.unit(Ga), align.unit(Gt)
    B = align.map_from_cross(M_pairs, kind)
    for _ in range(rounds):
        Cost = 1 - align.unit(Ua @ B) @ Ut.T
        P = sinkhorn(Cost, p, q, reg)
        M_pseudo = Ua.T @ (P / P.sum()) @ Ut * (weight * max(n_pairs, 1))
        B = align.map_from_cross(M_pairs + M_pseudo, kind)
    return B


# ----------------------------------------------------------------------------------------------
# Which items to label: random, local TypiClust, or coordinated (federated) TypiClust.
# ----------------------------------------------------------------------------------------------


def typicality(X: np.ndarray, nn: int = 20, block: int = 2048) -> np.ndarray:
    """Inverse mean distance to the ``nn`` nearest neighbours (TypiClust, Hacohen et al. 2022).

    Computed in row blocks so a large cluster never needs its full distance matrix in memory."""
    if len(X) <= 1:
        return np.ones(len(X))
    m = min(nn, len(X) - 1)
    sq = (X**2).sum(1)
    out = np.empty(len(X))
    for i in range(0, len(X), block):
        D = np.sqrt(np.clip(sq[i:i + block, None] - 2 * X[i:i + block] @ X.T + sq[None], 0, None))
        D[np.arange(len(D)), np.arange(i, i + len(D))] = np.inf
        out[i:i + block] = 1 / (np.partition(D, m - 1, 1)[:, :m].mean(1) + 1e-8)
    return out


def _prep(X):
    return align.unit(X - X.mean(0))


def select_local(feats: list[np.ndarray], budget: list[int], rng, how="typiclust") -> list[np.ndarray]:
    """Each site picks its own ``budget[k]`` items: at random, or by TypiClust on its own features."""
    out = []
    for X, b in zip(feats, budget):
        b = min(b, len(X))
        if how == "random" or b == 0:
            out.append(rng.choice(len(X), size=b, replace=False))
            continue
        Z = _prep(X)
        _, lab = kmeans(Z, b, rng)
        picks = []
        for c in range(b):
            idx = np.flatnonzero(lab == c)
            if len(idx):
                picks.append(idx[typicality(Z[idx]).argmax()])
        out.append(np.array(picks, dtype=int))
    return out


def select_federated(feats: list[np.ndarray], total: int, rng, refine: int = 5) -> list[np.ndarray]:
    """Coordinated TypiClust across sites for a total budget.

    1. k-FED clustering: each site runs k-means locally and sends centroids with counts; the server
       clusters these into ``total`` global clusters (no item leaves a site), then a few Lloyd rounds
       on per-site cluster sums refine them.
    2. Each global cluster is labelled by the site holding most of its mass, at that site's most
       typical member of the cluster (typicality is computed locally).
    """
    Zs = [_prep(X) for X in feats]  # features are already in a shared frame (site transforms applied)
    cents, counts = [], []
    for Z in Zs:
        C, lab = kmeans(Z, min(total, len(Z)), rng)
        cents.append(C)
        counts.append(np.bincount(lab, minlength=len(C)))
    G, _ = kmeans(np.concatenate(cents), total, rng, w=np.concatenate(counts).astype(float))
    for _ in range(refine):  # federated Lloyd: sites send per-cluster sums and counts
        S, N = np.zeros_like(G), np.zeros(len(G))
        for Z in Zs:
            lab = (-2 * Z @ G.T + (G**2).sum(1)).argmin(1)
            np.add.at(S, lab, Z)
            N += np.bincount(lab, minlength=len(G))
        G = np.where(N[:, None] > 0, S / np.maximum(N, 1)[:, None], G)
    labs = [(-2 * Z @ G.T + (G**2).sum(1)).argmin(1) for Z in Zs]
    mass = np.stack([np.bincount(lab, minlength=len(G)) for lab in labs])  # sites x clusters
    picks = [[] for _ in Zs]
    for c in range(len(G)):
        if mass[:, c].sum() == 0:
            continue
        k = int(mass[:, c].argmax())
        idx = np.flatnonzero(labs[k] == c)
        picks[k].append(idx[typicality(Zs[k][idx]).argmax()])
    return [np.array(p, dtype=int) for p in picks]
