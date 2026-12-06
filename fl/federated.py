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

import json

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
        rounds=10, ot_reg=0.05, lr=1.0, sgd_rounds=100, local_steps=5, prox_mu=0.1, trace=None,
        wp_batch=256, teacher_weight=1.0) -> Fitted:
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

    if method == "fedplato+sot":
        # hybrid: our one-round anchored map (pseudo-pair weight teacher_weight) is the teacher and the starting
        # point of federated SOTAlign's fine-tuning; anchor_weight is the KLOT weight, as for fed-sotalign
        f0 = fit("fedplato-global+anchor", sites, m_corpus, eps, delta, rng, shrink, kind="rot", corpus=corpus,
                 anchor_weight=teacher_weight, n_clusters=n_clusters, rounds=rounds, ot_reg=ot_reg)
        a_tf = f0.site_tf[0]
        Fm, Gm = sot_map([(a_tf(s.A_pairs), t_tf(s.T_pairs), a_tf(s.A_pool)) for s in sites], f0.B, t_tf(corpus),
                         alpha=anchor_weight, lr=lr, rounds=sgd_rounds, local_steps=local_steps, rng=rng)
        return Fitted([a_tf] * K, Fm, t_tf.then(Affine(np.zeros(Gm.shape[0]), Gm)))

    if method == "fed-sotalign":
        # federated SOTAlign: linear teacher on the pooled pairs (one secure sum; with the whitening of
        # both sides this is a regularised CCA, without it Procrustes: the paper's two closed-form
        # teachers), then linear layers trained with SigLIP + KLOT and averaged by FedAvg (see sot_map)
        if corpus is None:
            raise ValueError("fed-sotalign needs the public text corpus")
        a_tf = align.whitener(m_all, shrink)
        M = sum(align.privatize(align.cross(a_tf(s.A_pairs), t_tf(s.T_pairs)), sigma, rng) for s in sites)
        R = align.polar(M)
        Fm, Gm = sot_map([(a_tf(s.A_pairs), t_tf(s.T_pairs), a_tf(s.A_pool)) for s in sites], R, t_tf(corpus),
                         alpha=anchor_weight, lr=lr, rounds=sgd_rounds, local_steps=local_steps, rng=rng)
        return Fitted([a_tf] * K, Fm, t_tf.then(Affine(np.zeros(Gm.shape[0]), Gm)))

    if method in ("fed-wp", "central-wp"):
        # Wasserstein Procrustes (Grave, Joulin & Berthet, AISTATS 2019) anchored by the real pairs:
        # sample-level OT between the site's unlabeled anchors and public texts, no clustering.
        # central-wp pools every site's features at the server (non-private upper bound); fed-wp keeps
        # them at the sites, which send a d x k OT gradient per round (secure sum), sgd_rounds rounds.
        if corpus is None:
            raise ValueError("wasserstein procrustes needs the public text corpus")
        if np.isfinite(eps):
            raise ValueError("no DP accounting for the per-round OT gradients of wasserstein procrustes")
        a_tf = align.whitener(m_all, shrink)
        M = sum(align.cross(a_tf(s.A_pairs), t_tf(s.T_pairs)) for s in sites)
        feats = [a_tf(s.A_pool) for s in sites]
        if method == "central-wp":
            feats, batch = [np.concatenate(feats)], wp_batch * K
        else:
            batch = wp_batch
        B = wp_map(M, sum(len(s.A_pairs) for s in sites), feats, t_tf(corpus), weight=anchor_weight, lr=lr,
                   rounds=sgd_rounds, batch=batch, reg=ot_reg, rng=rng, trace=trace)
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
                         rounds=rounds, reg=ot_reg, kind=kind, rng=rng, trace=trace)
        return Fitted(a_tfs, B, t_tf)
    return Fitted(a_tfs, align.map_from_cross(sum(Ms), kind), t_tf)


METHODS = ["local", "paper-rot", "ridge", "rotavg", "fedavg", "fedprox", "fed-sotalign", "fedplato+sot", "fedplato-global",
           "fedplato-zca", "fedplato-std", "fedplato-ot", "fedplato-global+anchor", "fedplato-ot+anchor",
           "central+anchor", "fed-wp", "central-wp"]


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


def _log_sinkhorn(K: np.ndarray, eps: float, iters: int = 100) -> np.ndarray:
    """Entropic OT plan with unit row and column sums (as SOTAlign's Pi_n) for affinity ``K``.

    Cosine affinities lie in [-1, 1], so with eps >= 0.005 the kernel ``exp((K - max K) / eps)`` stays
    above 1e-174 and plain matrix scaling is stable in float64 (and much faster than log-domain)."""
    E = np.exp((K - K.max()) / eps)
    u = np.ones(len(K))
    for _ in range(iters):
        v = 1.0 / (E.T @ u)
        u = 1.0 / (E @ v)
    return u[:, None] * E * v[None, :]


def _cos_grad(X: np.ndarray, Y: np.ndarray, G: np.ndarray):
    """Cosine affinity ``K`` of the rows of ``X``, ``Y`` and the gradients of ``<G, K>`` w.r.t. ``X`` and ``Y``."""
    nx = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    ny = np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12
    Xn, Yn = X / nx, Y / ny
    K = Xn @ Yn.T
    gX = (G @ Yn - (G * K).sum(1, keepdims=True) * Xn) / nx
    gY = (G.T @ Xn - (G * K).sum(0)[:, None] * Yn) / ny
    return K, gX, gY


def sot_map(site_data: list[tuple[np.ndarray, np.ndarray, np.ndarray]], R: np.ndarray, Tc: np.ndarray,
            alpha: float, lr: float, rounds: int, local_steps: int, rng, eps: float = 0.05, eps_t: float = 0.01,
            batch: int = 128, wd: float = 1e-5, sinkhorn_iters: int = 100):
    """Federated SOTAlign (Roschmann, Krzakala et al., ICML 2026; arXiv 2602.23353), linear alignment layers.

    As in the paper (Alg. 1, Sec. 6, App. A.1): linear layers ``f`` (image) and ``g`` (text) into a
    shared space, a linear teacher ``R`` fitted on the pairs, and the loss
    ``SigLIP(cos(f(A), g(B)), I) + alpha * KLOT(K || K*)`` where, on a batch of unpaired images and
    texts, ``K = cos(f(X), g(Y))``, ``K* = cos(X R, Y)`` and ``KLOT = KL(OT_eps_t(K*) || OT_eps(K))``
    with gradient ``(OT_eps(K) - OT_eps_t(K*)) / eps`` (Thm 5.1). SigLIP logit scale and bias start at
    20 and -10 and are learned; LION optimizer; eps = 0.05, eps_t = 0.01, 100 Sinkhorn iterations.

    Federated adaptation: each site uses its own pairs and its own unpaired images; unpaired texts come
    from the public corpus; sites take ``local_steps`` LION steps (optimizer state kept per site) and
    the server averages ``f``, ``g`` and the logit parameters each round, weighted by pair count.
    Differences from the paper, forced by the setting: a few pairs per site instead of 10k pairs,
    a constant learning rate, smaller batches, and ``f`` starts at the teacher and ``g`` at the identity.
    Returns ``(F, G)``.
    """
    data = [(A, T, U) for A, T, U in site_data if len(U)]
    w = np.array([max(len(A), 1) for A, _, _ in data], dtype=float)
    F, Gm = R.copy(), np.eye(R.shape[1])
    s, b = 20.0, -10.0
    state = [dict(mF=0 * F, mG=0 * Gm, ms=0.0, mb=0.0) for _ in data]
    b1, b2 = 0.9, 0.99

    def lion(p, g, m, key, st):
        c = b1 * m + (1 - b1) * g
        st[key] = b2 * m + (1 - b2) * g
        return p - lr * (np.sign(c) + wd * p)

    for _ in range(rounds):
        locs = []
        for (A, T, U), st in zip(data, state):
            Fl, Gl, sl, bl = F.copy(), Gm.copy(), s, b
            for _ in range(local_steps):
                gF, gG, gs, gb = 0 * Fl, 0 * Gl, 0.0, 0.0
                if len(A) > 0:  # SigLIP on the site's pairs
                    n = len(A)
                    Kp, _, _ = _cos_grad(A @ Fl, T @ Gl, np.zeros((n, n)))
                    Y = 2 * np.eye(n) - 1
                    sig = 1 / (1 + np.exp(-(sl * Kp + bl)))
                    dlogit = (sig - (Y > 0)) / n  # d/dlogit of mean_i sum_j log(1 + exp(-y z))
                    _, gX, gY = _cos_grad(A @ Fl, T @ Gl, sl * dlogit)
                    gF, gG = gF + A.T @ gX, gG + T.T @ gY
                    gs, gb = (dlogit * Kp).sum(), dlogit.sum()
                if alpha > 0:  # KLOT on unpaired images of the site and public texts
                    m = min(batch, len(U))
                    X = U[rng.choice(len(U), m, replace=False)]
                    Yb = Tc[rng.choice(len(Tc), m, replace=False)]
                    Kt = align.unit(X @ R) @ align.unit(Yb).T
                    Ks, _, _ = _cos_grad(X @ Fl, Yb @ Gl, np.zeros((m, m)))
                    G = (_log_sinkhorn(Ks, eps, sinkhorn_iters) - _log_sinkhorn(Kt, eps_t, sinkhorn_iters)) / eps
                    _, gX, gY = _cos_grad(X @ Fl, Yb @ Gl, alpha * G)
                    gF, gG = gF + X.T @ gX, gG + Yb.T @ gY
                Fl = lion(Fl, gF, st["mF"], "mF", st)
                Gl = lion(Gl, gG, st["mG"], "mG", st)
                sl = float(lion(np.array(sl), gs, st["ms"], "ms", st))
                bl = float(lion(np.array(bl), gb, st["mb"], "mb", st))
            locs.append((Fl, Gl, sl, bl))
        tot = w.sum()
        F = sum(wi * l[0] for wi, l in zip(w, locs)) / tot
        Gm = sum(wi * l[1] for wi, l in zip(w, locs)) / tot
        s = float(sum(wi * l[2] for wi, l in zip(w, locs)) / tot)
        b = float(sum(wi * l[3] for wi, l in zip(w, locs)) / tot)
    return F, Gm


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
_kfed_cache: dict = {}


def _kfed_cached(feats: list[np.ndarray], k: int, rng):
    """kfed, remembered across calls that see the same pools, the same k and the same random state.

    The clusters depend only on the sites' unlabeled pools, k and the random generator's state, not on
    the pair budget or the pseudo-pair weight, so a grid over those reuses them. The generator is left
    in the state kfed would have left it in, so every later draw, and every result, is unchanged."""
    key = (k, json.dumps(rng.bit_generator.state, sort_keys=True, default=int),
           tuple((F.shape, float(F[:: max(1, len(F) // 64)].sum())) for F in feats))
    if key in _kfed_cache:
        G, N, state = _kfed_cache[key]
        rng.bit_generator.state = state
        return G, N
    G, N = kfed(feats, k, rng)
    if len(_kfed_cache) >= 8:
        _kfed_cache.pop(next(iter(_kfed_cache)))
    _kfed_cache[key] = (G, N, rng.bit_generator.state)
    return G, N


def _corpus_clusters(Tc: np.ndarray, k: int, rng, max_n: int = 20000):
    key = (Tc.shape, round(float(Tc[:50].sum()), 6), k)
    if key not in _corpus_cache:
        X = Tc if len(Tc) <= max_n else Tc[np.random.default_rng(0).choice(len(Tc), max_n, replace=False)]
        C, lab = kmeans(align.unit(X), k, np.random.default_rng(0))
        _corpus_cache.clear()
        _corpus_cache[key] = (C, np.bincount(lab, minlength=len(C)).astype(float))
    return _corpus_cache[key]


def anchored_map(M_pairs: np.ndarray, site_feats: list[np.ndarray], Tc: np.ndarray, n_pairs: int, weight: float,
                 n_clusters: int, rounds: int, reg: float, kind: str, rng, trace: list | None = None) -> np.ndarray:
    """Real pairs plus pseudo-pairs between anchor and text *cluster centroids*.

    Sites send only k-means centroids and counts of their (transformed) unlabeled features; the
    server clusters the public text corpus the same way. Starting from the map fitted on the real
    pairs, it alternates: transport the mapped anchor centroids onto the text centroids (entropic
    OT with the clusters' masses as marginals), add the plan as pseudo-pairs to the real pair
    statistic, refit. ``weight`` is the pseudo-pairs' total weight relative to the real pairs.
    """
    Ga, wa = _kfed_cached(site_feats, n_clusters, rng)
    Gt, wt = _corpus_clusters(Tc, n_clusters, rng)
    p, q = wa / wa.sum(), wt / wt.sum()
    Ua, Ut = align.unit(Ga), align.unit(Gt)
    B = align.map_from_cross(M_pairs, kind)
    if trace is not None:  # diagnostics only: nothing here changes the fit
        trace.append(dict(kind="anchor_init", B=B.copy(), Ua=Ua, Ut=Ut, p=p, q=q, wa=wa, wt=wt,
                          n_pairs=n_pairs, weight=weight))
    for _ in range(rounds):
        Cost = 1 - align.unit(Ua @ B) @ Ut.T
        P = sinkhorn(Cost, p, q, reg)
        M_pseudo = Ua.T @ (P / P.sum()) @ Ut * (weight * max(n_pairs, 1))
        B_new = align.map_from_cross(M_pairs + M_pseudo, kind)
        if trace is not None:
            trace.append(dict(kind="anchor_round", B=B_new.copy(), P=P / P.sum(), M_pseudo=M_pseudo,
                              objective=float(np.sum(B_new * (M_pairs + M_pseudo))),
                              ot_cost=float(np.sum(P / P.sum() * Cost)), step=float(np.linalg.norm(B_new - B))))
        B = B_new
    return B


def wp_map(M_pairs: np.ndarray, n_pairs: int, site_feats: list[np.ndarray], Tc: np.ndarray, weight: float,
           lr: float, rounds: int, batch: int, reg: float, rng, trace: list | None = None) -> np.ndarray:
    """Anchored Wasserstein Procrustes: projected gradient ascent on the orthogonal group of
    ``<B, M_pairs / n + weight * E[x^T P y]>``, where each round every site draws ``batch`` of its
    unlabeled anchors and as many public texts, solves an entropic OT between them under the current
    map (cosine cost) and sends ``x^T P y``; the server averages these (weighted by pool size), takes
    a step of size ``lr`` and projects with the polar factor. Starts at the pairs' rotation.
    ``weight`` plays the role it plays for the centroid pseudo-pairs (relative to the real pairs)."""
    Mp = M_pairs / max(n_pairs, 1)
    B = align.polar(M_pairs)
    feats = [align.unit(F) for F in site_feats if len(F)]
    w = np.array([len(F) for F in feats], dtype=float)
    Y_all = align.unit(Tc)
    if trace is not None:
        trace.append(dict(kind="wp_init", B=B.copy()))
    for r in range(rounds):
        G = 0.0
        for F, wk in zip(feats, w):
            m = min(batch, len(F), len(Y_all))
            X = F[rng.choice(len(F), m, replace=False)]
            Y = Y_all[rng.choice(len(Y_all), m, replace=False)]
            P = _log_sinkhorn(align.unit(X @ B) @ Y.T, reg) / m  # coupling with total mass 1
            G = G + wk * (X.T @ P @ Y)
        G = G / w.sum()
        grad = Mp + weight * G
        B_new = align.polar(B + lr * grad)
        if trace is not None:
            trace.append(dict(kind="wp_round", round=r, objective=float(np.sum(B_new * grad)),
                              step=float(np.linalg.norm(B_new - B)),
                              B=B_new.copy() if (r + 1) % 10 == 0 or r == rounds - 1 else None))
        B = B_new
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
