"""Run the federated alignment experiments on extracted features (CPU only).

    python -m fl.run --features features_flickr30k.npz --out results.csv \\
        --K 10 --alpha 0.5 --pairs 10 --site-variants clean,blur,jpeg,lowres,noise \\
        --eps inf,8,4,2,1 --selection random,typiclust,fed-typiclust --seeds 0,1,2

Features file (written by ``fl.extract``): ``anchor__<variant>`` [N, d] for each acquisition variant,
``text`` [N, k] (first caption of each item), ``split`` [N] in {train, val, test}, and optionally
``corpus`` [M, k], the public text corpus (all training captions). Every item of a site, its test
items included, is read in that site's variant, as if acquired on that site's scanner.

Public corpus (``--corpus-mode``): ``all`` (default) is every training caption, those of the sites'
items included; ``holdout`` uses only the captions of the training items that ``--holdout`` removes
from every site, so the corpus is disjoint from the sites' data; ``cross`` takes the corpus of another
features file (``--corpus-from``, same text encoder), e.g. COCO captions for Flickr30k. With
``--holdout`` set, ``all`` and ``holdout`` see the same site pools, so they compare like for like.

Method ``oracle`` is a reference, not a method: the global-whitening rotation fitted on every training
pair of every site (all pairs labelled, pooled). Each row records ``oracle_dist``, the distance
||B - B_oracle||_F / sqrt(d) of its map to that reference, for methods that share its frame.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
import time
import traceback

import os

import numpy as np

from fl import align, federated, sites as S

# methods whose map lives in the oracle's frame (global whitening of both sides), so oracle_dist applies
SHARED_FRAME = {"fedplato-global", "fedplato-global+anchor", "central+anchor", "rotavg", "fed-wp", "central-wp",
                "oracle"}


def load(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    out = {"anchors": {k.split("__", 1)[1]: z[k] for k in z.files if k.startswith("anchor__")},
           "text": z["text"], "split": z["split"].astype(str)}
    out["corpus"] = z["corpus"] if "corpus" in z.files else out["text"][out["split"] == "train"]
    out["label"] = z["label"] if "label" in z.files else None
    # which item each corpus caption belongs to (from fl.extract's sidecar JSON, when it is there)
    out["corpus_item"] = None
    side = path.rsplit(".", 1)[0] + ".json"
    if "corpus" in z.files and os.path.exists(side):
        try:
            caps = json.load(open(side))["captions"]
            train = np.flatnonzero(out["split"] == "train")
            item = np.repeat(train, [len(caps[i]) for i in train])
            if len(item) == len(out["corpus"]):
                out["corpus_item"] = item
        except Exception:  # an unreadable or mismatched sidecar: fall back to first captions
            pass
    return out


def pca_basis(m: dict, r: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-r principal directions from (aggregated) moments: what a server can compute federatedly."""
    mu, C = align.mean_cov(m)
    lam, V = np.linalg.eigh(C)
    return mu, V[:, ::-1][:, :r]


def public_corpus(data: dict, site: np.ndarray, held: np.ndarray, mode: str, cross: np.ndarray | None,
                  max_n: int) -> np.ndarray:
    if mode == "all":
        C = data["corpus"]
    elif mode == "holdout":
        if not len(held):
            raise SystemExit("--corpus-mode holdout needs --holdout > 0")
        if data["corpus_item"] is not None:  # every caption of the held-out items
            C = data["corpus"][np.isin(data["corpus_item"], held)]
        else:  # no sidecar: one caption per held-out item
            C = data["text"][held]
    elif mode == "cross":
        if cross is None:
            raise SystemExit("--corpus-mode cross needs --corpus-from")
        C = cross
    else:
        raise SystemExit(f"unknown --corpus-mode {mode}")
    if max_n and len(C) > max_n:
        C = C[np.sort(np.random.default_rng(0).choice(len(C), max_n, replace=False))]
    return C


def build(data: dict, K: int, alpha: float, variants: list[str], shift: float, seed: int, n_topics: int,
          adim: int | None, tdim: int | None, holdout: float = 0.0, corpus_mode: str = "all",
          cross: np.ndarray | None = None, corpus_max: int = 0):
    """Sites' anchor features (as acquired) for train and test items, and the transformed texts."""
    split, T = data["split"], data["text"].astype(np.float64)
    topic = S.topics(T, n_topics, seed=0)
    site = S.assign_sites(topic, split, K, alpha, seed)
    held = np.array([], dtype=int)
    if holdout > 0:  # training items no site holds (their captions can form an independent corpus)
        tr = np.flatnonzero((split == "train") & (site >= 0))
        held = np.sort(np.random.default_rng(10_000 + seed).choice(tr, int(round(holdout * len(tr))), replace=False))
        site = site.copy()
        site[held] = -1
    A_site = {}  # item -> features as acquired by its site
    d = next(iter(data["anchors"].values())).shape[1]
    shifts = S.affine_shifts(d, K, shift, seed) if shift > 0 else None
    sd = float(np.sqrt(data["anchors"][variants[0]][split == "train"].astype(np.float64).var(0).mean()))
    for k in range(K):
        idx = np.flatnonzero(site == k)
        A = data["anchors"][variants[k % len(variants)]][idx].astype(np.float64)
        if shifts:
            Ak, bk = shifts[k]
            A = A @ Ak + bk * sd
        for i, a in zip(idx, A):
            A_site[i] = a
    idx_all = np.array(sorted(A_site))
    A_all = np.stack([A_site[i] for i in idx_all])
    # federated PCA of the anchor (moments of every site's train pool), PCA of the public text corpus
    if adim:
        tr = split[idx_all] == "train"
        mu, V = pca_basis(align.merge([align.moments(A_all[tr & (site[idx_all] == k)]) for k in range(K)]), adim)
        A_all = (A_all - mu) @ V
    corpus = public_corpus(data, site, held, corpus_mode, cross, corpus_max).astype(np.float64)
    if tdim:
        mu_t, Vt = pca_basis(align.moments(corpus), tdim)
        T, corpus = (T - mu_t) @ Vt, (corpus - mu_t) @ Vt
    A = np.zeros((len(split), A_all.shape[1]))
    A[idx_all] = A_all
    return site, A, T, corpus


def evaluate(fitted, site, A, T, split, K, part="test", label=None) -> dict:
    test = np.flatnonzero((split == part) & (site >= 0))
    Z = np.zeros((len(test), np.atleast_2d(fitted.text_tf(T[:1])).shape[1]))
    for k in range(K):
        sel = site[test] == k
        if sel.any():
            Z[sel] = fitted.read(k, A[test[sel]])
    Tc = fitted.text_tf(T[test])
    # distinct candidate texts: identical embeddings count once
    _, first, inv = np.unique(np.round(T[test], 6), axis=0, return_index=True, return_inverse=True)
    out = align.retrieval(Z, Tc[first], inv.ravel())
    if label is not None:  # does the top retrieved report have the same coarse label as the query's study?
        lab_q, lab_t = label[test], label[test][first]
        S = align.unit(Z) @ align.unit(Tc[first]).T
        for k in (1, 5):
            top = np.argsort(-S, 1)[:, :k]
            out[f"i2t_label@{k}"] = float((lab_t[top] == lab_q[:, None]).mean())
        out["label_chance"] = float(max(lab_q.mean(), 1 - lab_q.mean()))
    per = []
    for k in range(K):
        sel = site[test] == k
        if sel.sum() >= 5:
            r = align.retrieval(Z[sel], Tc[first], inv.ravel()[sel])
            per.append(r["i2t_R@1"])
    out["site_mean_i2t_R@1"] = float(np.mean(per)) if per else float("nan")
    out["site_min_i2t_R@1"] = float(np.min(per)) if per else float("nan")
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--out", default="results.csv")
    p.add_argument("--K", default="10")
    p.add_argument("--alpha", default="0.5", help="Dirichlet label skew; inf = IID")
    p.add_argument("--pairs", default="10", help="pairs per site (local selection) / per site on average (federated)")
    p.add_argument("--site-variants", default="clean")
    p.add_argument("--shift", default="0", help="strength of a random affine shift per site (0 = none)")
    p.add_argument("--eps", default="inf")
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--selection", default="random")
    p.add_argument("--methods", default=",".join(federated.METHODS))
    p.add_argument("--kind", default="cov,rot", help="map from the cross-moment: cov and/or rot")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--topics", type=int, default=20)
    p.add_argument("--adim", type=int, default=256, help="federated PCA of the anchor (0 = off)")
    p.add_argument("--tdim", type=int, default=256, help="PCA of the public text corpus (0 = off)")
    p.add_argument("--anchor-weight", default="1,4", help="pseudo-pair weight relative to real pairs (+anchor); KLOT weight alpha (fed-sotalign)")
    p.add_argument("--clusters", type=int, default=64, help="centroids per side for +anchor")
    p.add_argument("--ot-reg", type=float, default=0.05, help="entropic regularisation of the centroid OT (+anchor)")
    p.add_argument("--anchor-rounds", type=int, default=10, help="alternating refits of the pseudo-pairs (+anchor)")
    p.add_argument("--lr", default="0.3,3", help="learning rates tried for fedavg / fedprox / fed-sotalign (chosen on val)")
    p.add_argument("--sgd-rounds", type=int, default=100, help="communication rounds for fedavg / fedprox / fed-sotalign")
    p.add_argument("--teacher-weight", type=float, default=1.0, help="pseudo-pair weight of the hybrid's teacher")
    p.add_argument("--wp-batch", type=int, default=256, help="samples per site per round (fed-wp, central-wp)")
    p.add_argument("--holdout", type=float, default=0.0, help="fraction of training items held by no site")
    p.add_argument("--corpus-mode", default="all", choices=["all", "holdout", "cross"])
    p.add_argument("--corpus-from", default="", help="features file whose corpus is used (--corpus-mode cross)")
    p.add_argument("--corpus-max", type=int, default=0, help="subsample the public corpus to this size (0 = all)")
    p.add_argument("--shrink", default="0.3,1,3,1e6",
                   help="whitening strength: covariance + shrink * mean eigenvalue; large = centring only")
    a = p.parse_args(argv)

    data = load(a.features)
    split = data["split"]
    cross = load(a.corpus_from)["corpus"] if a.corpus_from else None
    lst = lambda s, f=str: [f(x) for x in s.split(",") if x != ""]  # noqa: E731
    variants = lst(a.site_variants)
    missing = [v for v in variants if v not in data["anchors"]]
    if missing:
        sys.exit(f"variants {missing} not in features (have {list(data['anchors'])})")
    t0, n_rows, writer = time.time(), 0, None
    fout = open(a.out, "w", newline="")  # rows are written as they come, so a crash keeps them
    grid = itertools.product(lst(a.seeds, int), lst(a.K, int), lst(a.alpha, float), lst(a.shift, float))
    for seed, K, alpha, shift in grid:
        site, A, T, corpus = build(data, K, alpha, variants, shift, seed, a.topics, a.adim or None, a.tdim or None,
                                   a.holdout, a.corpus_mode, cross, a.corpus_max)
        m_corpus = align.moments(corpus)
        train = [np.flatnonzero((site == k) & (split == "train")) for k in range(K)]
        full = [federated.Site(A[ix], A[ix], T[ix]) for ix in train]  # every training pair (oracle only)
        oracle = {}

        def oracle_map(shrink, kind):
            if (shrink, kind) not in oracle:
                oracle[(shrink, kind)] = federated.fit("fedplato-global", full, m_corpus, np.inf, a.delta, None,
                                                       shrink, kind=kind)
            return oracle[(shrink, kind)]
        # features used to choose pairs: each site's pool whitened with its own moments (shared frame)
        sel_feats = [align.whitener(align.moments(A[ix]), 1.0)(A[ix]) for ix in train]
        for n, how in itertools.product(lst(a.pairs, int), lst(a.selection)):
            rng = np.random.default_rng(1000 * seed + n)
            if how == "fed-typiclust":
                pick = federated.select_federated(sel_feats, n * K, rng)
            else:
                pick = federated.select_local(sel_feats, [n] * K, rng, "random" if how == "random" else "typiclust")
            sites = [federated.Site(A[ix], A[ix[p]], T[ix[p]]) for ix, p in zip(train, pick)]
            n_pairs = int(sum(len(p) for p in pick))
            for eps, method, kind, shrink, aw, lr in itertools.product(
                    lst(a.eps, float), lst(a.methods), lst(a.kind), lst(a.shrink, float),
                    lst(a.anchor_weight, float), lst(a.lr, float)):
                sot = method in ("fed-sotalign", "fedplato+sot")
                wp = method in ("fed-wp", "central-wp")
                trained = method in ("fedavg", "fedprox", "fed-sotalign", "fedplato+sot") or wp
                if not (method.endswith("+anchor") or sot or wp) and aw != lst(a.anchor_weight, float)[0]:
                    continue
                if not trained and lr != lst(a.lr, float)[0]:
                    continue
                if trained and kind != lst(a.kind)[0]:
                    continue  # a trained map, not a rotation or cross-moment
                if method == "oracle" and (eps != lst(a.eps, float)[0] or how != lst(a.selection)[0]
                                           or n != lst(a.pairs, int)[0]):
                    continue  # uses every pair: no budget, selection or DP
                if method in ("paper-rot", "ridge") and (kind != lst(a.kind)[0] or shrink != lst(a.shrink, float)[0]):
                    continue  # no whitening and a fixed map form: run once
                if method == "rotavg" and kind != lst(a.kind)[0]:
                    continue  # always a rotation
                cfg = dict(seed=seed, K=K, alpha=alpha, shift=shift, variants="+".join(variants), pairs_per_site=n,
                           n_pairs=n_pairs if method != "oracle" else int(sum(len(ix) for ix in train)),
                           selection=how, eps=eps, method=method, kind=kind, shrink=shrink,
                           anchor_weight=aw if (method.endswith("+anchor") or sot or wp) else 0.0,
                           lr=lr if trained else 0.0, sgd_rounds=a.sgd_rounds,
                           clusters=a.clusters, ot_reg=a.ot_reg, anchor_rounds=a.anchor_rounds,
                           adim=a.adim, tdim=a.tdim, holdout=a.holdout, corpus_mode=a.corpus_mode,
                           corpus_size=len(corpus), wp_batch=a.wp_batch if wp else 0,
                           teacher_weight=a.teacher_weight if method == "fedplato+sot" else 0.0)
                try:
                    if method == "oracle":
                        fitted = oracle_map(shrink, kind)
                    else:
                        fitted = federated.fit(method, sites, m_corpus, eps, a.delta, np.random.default_rng(seed),
                                               shrink, kind=kind, corpus=corpus, anchor_weight=aw,
                                               n_clusters=a.clusters, lr=lr, sgd_rounds=a.sgd_rounds,
                                               ot_reg=a.ot_reg, rounds=a.anchor_rounds, wp_batch=a.wp_batch,
                                               teacher_weight=a.teacher_weight)
                    r = evaluate(fitted, site, A, T, split, K, "test", data["label"])
                    r["oracle_dist"] = float("nan")
                    if method in SHARED_FRAME and kind == "rot" and not isinstance(fitted.B, list):
                        Bo = oracle_map(shrink, "rot").B
                        if fitted.B.shape == Bo.shape:
                            r["oracle_dist"] = float(np.linalg.norm(fitted.B - Bo) / np.sqrt(Bo.shape[0]))
                    v = {f"val_{k}": x for k, x in evaluate(fitted, site, A, T, split, K, "val", data["label"]).items()}
                except Exception:  # one bad setting must not lose the rest of the grid
                    print("FAILED", json.dumps(cfg), file=sys.stderr)
                    traceback.print_exc()
                    continue
                row = cfg | v | r
                if writer is None:
                    writer = csv.DictWriter(fout, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                fout.flush()
                n_rows += 1
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        print(f"[{time.time() - t0:.0f}s] done seed={seed} K={K} alpha={alpha} shift={shift}", file=sys.stderr, flush=True)
    fout.close()
    print(f"wrote {n_rows} rows to {a.out} in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
