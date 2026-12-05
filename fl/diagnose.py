"""Diagnostics for the theory: the quantities in Theorems 1-2 and their corollaries, measured.

    python -m fl.diagnose --features feats_flickr30k.npz --out diag/ --K 10 --alpha 0.3,inf \\
        --pairs 1,2,5,10,20 --clusters 64,256,1024 --anchor-weight 0.5,1,2 --seeds 0,1,2

Runs on the saved features (CPU) and fits nothing that ``fl.run`` does not fit: the pairs-only map,
FedPlato's anchored map and anchored Wasserstein Procrustes, with their per-round traces. The
reference ``B_o`` is the oracle rotation (every training pair of every site, pooled), standing in
for the unknown Q_0. Writes, in ``--out``:

- ``summary.csv``: one row per (seed, alpha, pairs, clusters, weight): eps_n = ||M_n/n - C_n B_o||_F,
  eta_xi = ||M_ps/(w n) - C_u B_o||_F, lambda_min and rank of C_n, C_u and C_n + w C_u, the bounds of
  Theorems 1 and 2 (inf when the matrix is singular), the measured errors ||B - B_o||_F, the
  corollary's prediction (pseudo-pairs help iff eta_xi / lambda_min(C_u) < eps_n / lambda_min(C_n))
  against what happened, test and val R@1, and site heterogeneity.
- ``rounds.csv``: per refit round of the anchored map and every 10 rounds of Wasserstein Procrustes:
  objective, step, OT cost and plan entropy, val and test R@1, distance to B_o.
- ``spectra.npz``: eigenvalues of C_n, C_u, C_n + w C_u and singular values of M_n, M_ps and the
  oracle cross-moment, keyed by setting.
- ``heavy_<setting>.npz`` for the settings in ``--heavy`` (seed ``--heavy-seed``): the transport plan
  and map of every round, the centroids and their masses, each site's mass over the global centroids,
  and the test embeddings (mapped images, texts) of the final map.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import sys
import time

import numpy as np

from fl import align, federated
from fl.run import build, evaluate, load


def _eig(C):
    return np.clip(np.linalg.eigvalsh((C + C.T) / 2), 0, None)


def _lmin(ev, tol=1e-10):
    return float(ev[0]) if ev[0] > tol * max(ev[-1], 1e-300) else 0.0


def _bound(num, lam):
    return float(2 * num / lam) if lam > 0 else float("inf")


def _entropy(P):
    P = P[P > 0]
    return float(-(P * np.log(P)).sum())


class Writer:
    def __init__(self, path):
        self.f, self.w = open(path, "w", newline=""), None

    def row(self, r):
        if self.w is None:
            self.w = csv.DictWriter(self.f, fieldnames=list(r))
            self.w.writeheader()
        self.w.writerow(r)
        self.f.flush()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--K", type=int, default=10)
    p.add_argument("--alpha", default="0.3,inf")
    p.add_argument("--pairs", default="1,2,5,10,20")
    p.add_argument("--clusters", default="64,256,1024")
    p.add_argument("--anchor-weight", default="0.5,1,2")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--selection", default="fed-typiclust")
    p.add_argument("--site-variants", default="clean,blur,jpeg,lowres,noise")
    p.add_argument("--shrink", type=float, default=1e6)
    p.add_argument("--adim", type=int, default=256)
    p.add_argument("--tdim", type=int, default=256)
    p.add_argument("--topics", type=int, default=20)
    p.add_argument("--ot-reg", type=float, default=0.05)
    p.add_argument("--anchor-rounds", type=int, default=10)
    p.add_argument("--wp-lr", type=float, default=3.0, help="0 skips Wasserstein Procrustes")
    p.add_argument("--wp-rounds", type=int, default=100)
    p.add_argument("--wp-batch", type=int, default=256)
    p.add_argument("--holdout", type=float, default=0.0)
    p.add_argument("--corpus-mode", default="all", choices=["all", "holdout", "cross"])
    p.add_argument("--corpus-from", default="")
    p.add_argument("--corpus-max", type=int, default=0)
    p.add_argument("--heavy", default="2:256:1,10:256:1", help="pairs:clusters:weight settings saved in full")
    p.add_argument("--heavy-seed", type=int, default=0)
    a = p.parse_args(argv)

    lst = lambda s, f=str: [f(x) for x in s.split(",") if x != ""]  # noqa: E731
    heavy = {tuple(float(x) for x in h.split(":")) for h in lst(a.heavy)}
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    data = load(a.features)
    cross = load(a.corpus_from)["corpus"] if a.corpus_from else None
    split, variants, K = data["split"], lst(a.site_variants), a.K
    summ, rnds = Writer(os.path.join(a.out, "summary.csv")), Writer(os.path.join(a.out, "rounds.csv"))
    spectra, t0 = {}, time.time()

    for seed, alpha in itertools.product(lst(a.seeds, int), lst(a.alpha, float)):
        site, A, T, corpus = build(data, K, alpha, variants, 0.0, seed, a.topics, a.adim or None, a.tdim or None,
                                   a.holdout, a.corpus_mode, cross, a.corpus_max)
        m_corpus = align.moments(corpus)
        train = [np.flatnonzero((site == k) & (split == "train")) for k in range(K)]
        full = [federated.Site(A[ix], A[ix], T[ix]) for ix in train]
        orc = federated.fit("fedplato-global", full, m_corpus, np.inf, 1e-5, None, a.shrink, kind="rot")
        a_tf, t_tf = orc.site_tf[0], orc.text_tf
        Bo = orc.B
        N = sum(len(ix) for ix in train)
        M_full = sum(align.cross(a_tf(s.A_pairs), t_tf(s.T_pairs)) for s in full) / N
        # heterogeneity of the sites' unlabeled pools (whitened frame)
        Cs = [align.mean_cov(align.moments(a_tf(s.A_pool)))[1] for s in full]
        C_all = align.mean_cov(align.merge([align.moments(a_tf(s.A_pool)) for s in full]))[1]
        het_cov = float(np.mean([np.linalg.norm(C - C_all) / np.linalg.norm(C_all) for C in Cs]))
        het_rot = float(np.mean([np.linalg.norm(align.polar(align.cross(a_tf(s.A_pairs), t_tf(s.T_pairs))) - Bo)
                                 / np.sqrt(len(Bo)) for s in full]))  # local oracle rotation vs global
        tag0 = f"s{seed}_a{alpha}"
        spectra[f"{tag0}_M_full_sv"] = np.linalg.svd(M_full, compute_uv=False)
        r_oracle = evaluate(orc, site, A, T, split, K, "test")["i2t_R@1"]
        sel_feats = [align.whitener(align.moments(A[ix]), 1.0)(A[ix]) for ix in train]

        for n in lst(a.pairs, int):
            rng = np.random.default_rng(1000 * seed + n)  # the same pairs fl.run picks
            if a.selection == "fed-typiclust":
                pick = federated.select_federated(sel_feats, n * K, rng)
            else:
                pick = federated.select_local(sel_feats, [n] * K, rng, "random" if a.selection == "random" else "typiclust")
            sites = [federated.Site(A[ix], A[ix[q]], T[ix[q]]) for ix, q in zip(train, pick)]
            n_pairs = int(sum(len(q) for q in pick))
            Xa = np.concatenate([align.unit(a_tf(s.A_pairs)) for s in sites])
            Xt = np.concatenate([align.unit(t_tf(s.T_pairs)) for s in sites])
            M_n = Xa.T @ Xt
            C_n = Xa.T @ Xa / n_pairs
            ev_n = _eig(C_n)
            eps_n = float(np.linalg.norm(M_n / n_pairs - C_n @ Bo))
            B_pairs = align.polar(M_n)
            f_pairs = federated.Fitted([a_tf] * K, B_pairs, t_tf)
            r_pairs = evaluate(f_pairs, site, A, T, split, K, "test")["i2t_R@1"]
            err_pairs = float(np.linalg.norm(B_pairs - Bo))
            tag1 = f"{tag0}_n{n}"
            spectra[f"{tag1}_C_n_eig"], spectra[f"{tag1}_M_n_sv"] = ev_n, np.linalg.svd(M_n / n_pairs, compute_uv=False)

            for c, w in itertools.product(lst(a.clusters, int), lst(a.anchor_weight, float)):
                tr = []
                fit = federated.fit("fedplato-global+anchor", sites, m_corpus, np.inf, 1e-5, np.random.default_rng(seed),
                                    a.shrink, kind="rot", corpus=corpus, anchor_weight=w, n_clusters=c,
                                    rounds=a.anchor_rounds, ot_reg=a.ot_reg, trace=tr)
                init, last = tr[0], tr[-1]
                Ua, pa = init["Ua"], init["p"]
                C_u = Ua.T @ (Ua * pa[:, None])
                ev_u, ev_s = _eig(C_u), _eig(C_n + w * C_u)
                M_ps = last["M_pseudo"] / (w * max(n_pairs, 1))
                eta_xi = float(np.linalg.norm(M_ps - C_u @ Bo))
                lam_n, lam_u, lam_s = _lmin(ev_n), _lmin(ev_u), _lmin(ev_s)
                err_anchor = float(np.linalg.norm(fit.B - Bo))
                ev_te = evaluate(fit, site, A, T, split, K, "test")
                ev_va = evaluate(fit, site, A, T, split, K, "val")
                # each site's share of the global centroids (label-skew seen by the clustering)
                masses = np.stack([np.bincount(np.argmax(align.unit(a_tf(s.A_pool)) @ Ua.T, 1), minlength=len(Ua))
                                   / len(s.A_pool) for s in sites])
                tv = float(np.mean(0.5 * np.abs(masses - pa[None]).sum(1)))
                if lam_u == 0 and lam_n == 0:
                    pred = ""  # both singular: the corollary says nothing
                else:
                    pred = (eta_xi / lam_u if lam_u > 0 else float("inf")) < (eps_n / lam_n if lam_n > 0 else float("inf"))
                tag = f"{tag1}_c{c}_w{w}"
                spectra[f"{tag}_C_u_eig"], spectra[f"{tag}_C_sum_eig"] = ev_u, ev_s
                spectra[f"{tag}_M_ps_sv"] = np.linalg.svd(M_ps, compute_uv=False)
                summ.row(dict(seed=seed, K=K, alpha=alpha, pairs_per_site=n, n_pairs=n_pairs, clusters=c,
                              clusters_found=len(Ua), weight=w, d=len(Bo), N_train=N,
                              eps_n=eps_n, eta_xi=eta_xi, lam_min_C_n=lam_n, rank_C_n=int((ev_n > 1e-10 * ev_n[-1]).sum()),
                              lam_p10_C_u=float(np.quantile(ev_u, 0.1)), lam_p10_sum=float(np.quantile(ev_s, 0.1)),
                              lam_min_C_u=lam_u, rank_C_u=int((ev_u > 1e-10 * ev_u[-1]).sum()), lam_min_sum=lam_s,
                              bound_thm1=_bound(eps_n, lam_n), bound_thm2=_bound(eps_n + w * eta_xi, lam_s),
                              err_pairs=err_pairs, err_anchor=err_anchor, predicted_help=pred,
                              actual_help_err=bool(err_anchor < err_pairs), actual_help_R1=bool(ev_te["i2t_R@1"] > r_pairs),
                              R1_pairs=r_pairs, R1_anchor=ev_te["i2t_R@1"], val_R1_anchor=ev_va["i2t_R@1"],
                              R1_oracle=r_oracle, het_cov=het_cov, het_rot=het_rot, het_cluster_tv=tv,
                              final_ot_cost=last["ot_cost"], final_plan_entropy=_entropy(last["P"])))
                heavy_on = seed == a.heavy_seed and (float(n), float(c), float(w)) in heavy
                Bs, Ps = [init["B"]], []
                for i, t in enumerate(tr):
                    if t["kind"] != "anchor_round" and i:
                        continue
                    f = federated.Fitted([a_tf] * K, t["B"], t_tf)
                    rnds.row(dict(seed=seed, alpha=alpha, pairs_per_site=n, clusters=c, weight=w, method="fedplato+anchor",
                                  round=i, objective=t.get("objective", float("nan")), step=t.get("step", float("nan")),
                                  ot_cost=t.get("ot_cost", float("nan")),
                                  plan_entropy=_entropy(t["P"]) if "P" in t else float("nan"),
                                  oracle_dist=float(np.linalg.norm(t["B"] - Bo) / np.sqrt(len(Bo))),
                                  val_R1=evaluate(f, site, A, T, split, K, "val")["i2t_R@1"],
                                  test_R1=evaluate(f, site, A, T, split, K, "test")["i2t_R@1"]))
                    if heavy_on and i:
                        Bs.append(t["B"])
                        Ps.append(t["P"])
                if heavy_on:
                    test = np.flatnonzero((split == "test") & (site >= 0))
                    Z = np.zeros((len(test), Bo.shape[1]))
                    for k in range(K):
                        s_ = site[test] == k
                        Z[s_] = fit.read(k, A[test[s_]])
                    np.savez_compressed(os.path.join(a.out, f"heavy_{tag}.npz"), B_rounds=np.array(Bs, np.float32),
                                        P_rounds=np.array(Ps, np.float32), B_oracle=Bo.astype(np.float32),
                                        anchor_centroids=Ua.astype(np.float32), text_centroids=init["Ut"].astype(np.float32),
                                        p=pa, q=init["q"], site_masses=masses.astype(np.float32),
                                        test_img=Z.astype(np.float16), test_txt=fit.text_tf(T[test]).astype(np.float16),
                                        test_site=site[test], M_n=M_n.astype(np.float32))

            if a.wp_lr > 0:  # anchored Wasserstein Procrustes, every 10th round
                for w in lst(a.anchor_weight, float):
                    tr = []
                    fit = federated.fit("fed-wp", sites, m_corpus, np.inf, 1e-5, np.random.default_rng(seed), a.shrink,
                                        kind="rot", corpus=corpus, anchor_weight=w, lr=a.wp_lr, sgd_rounds=a.wp_rounds,
                                        ot_reg=a.ot_reg, wp_batch=a.wp_batch, trace=tr)
                    for t in tr:
                        if t.get("B") is None:
                            continue
                        f = federated.Fitted([a_tf] * K, t["B"], t_tf)
                        rnds.row(dict(seed=seed, alpha=alpha, pairs_per_site=n, clusters=0, weight=w, method="fed-wp",
                                      round=t.get("round", -1) + 1, objective=t.get("objective", float("nan")),
                                      step=t.get("step", float("nan")), ot_cost=float("nan"), plan_entropy=float("nan"),
                                      oracle_dist=float(np.linalg.norm(t["B"] - Bo) / np.sqrt(len(Bo))),
                                      val_R1=evaluate(f, site, A, T, split, K, "val")["i2t_R@1"],
                                      test_R1=evaluate(f, site, A, T, split, K, "test")["i2t_R@1"]))
            print(f"[{time.time() - t0:.0f}s] seed={seed} alpha={alpha} pairs={n}", file=sys.stderr, flush=True)
        np.savez_compressed(os.path.join(a.out, "spectra.npz"), **spectra)  # after every seed and alpha
    print(f"done in {time.time() - t0:.0f}s: {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
