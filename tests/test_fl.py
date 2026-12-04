"""fl/: closed-form federated alignment on a synthetic world (numpy only, runs in seconds)."""

import numpy as np
import pytest

from fl import align, federated, run, synthetic


def test_retrieval_is_perfect_for_identical_spaces():
    X = np.random.default_rng(0).normal(size=(50, 8))
    r = align.retrieval(X, X, np.arange(50))
    assert r["i2t_R@1"] == 1.0 and r["t2i_R@1"] == 1.0


def test_degenerate_map_scores_zero_not_one():
    Z = np.zeros((20, 4))
    T = np.random.default_rng(0).normal(size=(20, 4))
    assert align.retrieval(Z, T, np.arange(20))["i2t_R@1"] == 0.0


def test_whitener_whitens_and_moments_merge_exactly():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 6)) @ rng.normal(size=(6, 6)) + 3
    parts = np.array_split(X, 7)
    m = align.merge([align.moments(p) for p in parts])
    mu, C = align.mean_cov(m)
    assert np.allclose(mu, X.mean(0)) and np.allclose(C, np.cov(X.T, bias=True))
    Z = align.whitener(m, shrink=0.0)(X)
    assert np.allclose(np.cov(Z.T, bias=True), np.eye(6), atol=1e-8)


def test_gaussian_ot_carries_the_site_moments_onto_the_reference():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=(5000, 5)) @ rng.normal(size=(5, 5))
    Q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    site = ref @ ((Q * np.exp(rng.normal(size=5))) @ Q.T) + 4  # symmetric positive shift
    T = align.gaussian_ot(align.moments(site), align.moments(ref), shrink=0.0)
    out = T(site)
    assert np.allclose(out.mean(0), ref.mean(0), atol=1e-8)
    assert np.allclose(np.cov(out.T, bias=True), np.cov(ref.T, bias=True), atol=1e-6)
    assert np.allclose(out, ref, atol=1e-6)  # symmetric positive affine shift: undone exactly


def test_affine_then_composes():
    rng = np.random.default_rng(2)
    f = align.Affine(rng.normal(size=3), rng.normal(size=(3, 4)), rng.normal(size=4))
    g = align.Affine(rng.normal(size=4), rng.normal(size=(4, 2)), rng.normal(size=2))
    X = rng.normal(size=(10, 3))
    assert np.allclose(f.then(g)(X), g(f(X)))


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    p = tmp_path_factory.mktemp("w") / "syn.npz"
    np.savez_compressed(p, **synthetic.make(seed=0))
    return str(p)


def _site_data(world, K=8, alpha=0.5, variants=("clean",), n=5, seed=0):
    data = run.load(world)
    site, A, T, corpus = run.build(data, K, alpha, list(variants), 0.0, seed, 10, None, None)
    split = data["split"]
    rng = np.random.default_rng(seed)
    train = [np.flatnonzero((site == k) & (split == "train")) for k in range(K)]
    picks = [rng.choice(len(ix), size=min(n, len(ix)), replace=False) for ix in train]
    sites = [federated.Site(A[ix], A[ix[p]], T[ix[p]]) for ix, p in zip(train, picks)]
    return sites, align.moments(corpus), (site, A, T, split, K)


def test_fedplato_global_equals_the_centralised_fit(world):
    sites, mc, ev = _site_data(world)
    # the cross-moment is exact; compare kind="cov" (the polar factor is not unique with fewer pairs
    # than dimensions: the SVD completes it arbitrarily outside the pairs' span, as the paper notes)
    fed = federated.fit("fedplato-global", sites, mc, kind="cov")
    pooled = federated.Site(np.concatenate([s.A_pool for s in sites]), np.concatenate([s.A_pairs for s in sites]),
                            np.concatenate([s.T_pairs for s in sites]))
    cen = federated.fit("fedplato-global", [pooled], mc, kind="cov")
    assert np.allclose(fed.B, cen.B)


def test_federation_beats_local_and_partial_whitening_helps(world):
    sites, mc, ev = _site_data(world, n=5)
    r = {m: run.evaluate(federated.fit(m, sites, mc), *ev)["i2t_R@1"] for m in ("local", "paper-rot", "fedplato-global")}
    assert r["fedplato-global"] > r["local"]
    assert r["fedplato-global"] > r["paper-rot"]


def test_full_whitening_amplifies_nuisance_with_few_pairs(world):
    """Theorem 3(ii): a rotation is right only without anchor nuisance; full whitening inflates it."""
    sites, mc, ev = _site_data(world, n=5)
    full = run.evaluate(federated.fit("fedplato-global", sites, mc, shrink=0.01), *ev)["i2t_R@1"]
    part = run.evaluate(federated.fit("fedplato-global", sites, mc, shrink=1.0), *ev)["i2t_R@1"]
    assert part > full


def test_local_ot_undoes_site_shift(world):
    sites, mc, ev = _site_data(world, variants=("clean", "shift0", "shift1", "shift2", "shift3"), n=5)
    g = run.evaluate(federated.fit("fedplato-global", sites, mc), *ev)["i2t_R@1"]
    ot = run.evaluate(federated.fit("fedplato-ot", sites, mc), *ev)["i2t_R@1"]
    assert ot > g


def test_privacy_costs_accuracy_monotonically_on_average(world):
    sites, mc, ev = _site_data(world, n=20)
    scores = []
    for eps in (np.inf, 4.0, 0.5):
        s = [run.evaluate(federated.fit("fedplato-global", sites, mc, eps=eps, rng=np.random.default_rng(i)), *ev)["i2t_R@1"]
             for i in range(3)]
        scores.append(np.mean(s))
    assert scores[0] >= scores[1] >= scores[2]


def test_selection_returns_budgets(world):
    sites, _, _ = _site_data(world, K=5, n=40)
    feats = [s.A_pool for s in sites]
    rng = np.random.default_rng(0)
    loc = federated.select_local(feats, [6] * 5, rng)
    assert all(len(p) <= 6 and len(set(p)) == len(p) for p in loc)
    fed = federated.select_federated(feats, 30, rng)
    assert 0 < sum(len(p) for p in fed) <= 30


def test_centroid_pseudo_pairs_help_with_one_pair_per_site(world):
    sites, mc, ev = _site_data(world, n=1)
    corpus = run.load(world)["corpus"].astype(float)
    plain = run.evaluate(federated.fit("fedplato-global", sites, mc), *ev)["i2t_R@1"]
    anch = run.evaluate(federated.fit("fedplato-global+anchor", sites, mc, corpus=corpus, n_clusters=30,
                                      anchor_weight=4.0), *ev)["i2t_R@1"]
    assert anch > plain


def test_fedavg_learns_and_central_anchor_runs(world):
    sites, mc, ev = _site_data(world, n=20)
    corpus = run.load(world)["corpus"].astype(float)
    fa = run.evaluate(federated.fit("fedavg", sites, mc, corpus=corpus, lr=1.0, sgd_rounds=50,
                                    rng=np.random.default_rng(0)), *ev)["i2t_R@1"]
    assert fa > 0.2  # far above chance (1/1000)
    ca = run.evaluate(federated.fit("central+anchor", sites, mc, corpus=corpus, n_clusters=30), *ev)["i2t_R@1"]
    assert ca > 0.5


def test_fed_sotalign_runs_and_keeps_teacher_quality(world):
    sites, mc, ev = _site_data(world, n=5)
    corpus = run.load(world)["corpus"].astype(float)
    teacher = run.evaluate(federated.fit("fedplato-global", sites, mc), *ev)["i2t_R@1"]
    sot = run.evaluate(federated.fit("fed-sotalign", sites, mc, corpus=corpus, lr=1e-3, sgd_rounds=10,
                                     anchor_weight=1.0, rng=np.random.default_rng(0)), *ev)["i2t_R@1"]
    assert sot > 0.5 * teacher > 0


def test_sgd_stops_before_diverging(world):
    sites, mc, ev = _site_data(world, n=5)
    corpus = run.load(world)["corpus"].astype(float)
    f = federated.fit("fedavg", sites, mc, corpus=corpus, lr=1e6, sgd_rounds=20, rng=np.random.default_rng(0))
    assert np.isfinite(f.B).all()


def test_cosine_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    X, Y, G = rng.normal(size=(4, 3)), rng.normal(size=(5, 3)), rng.normal(size=(4, 5))
    K, gX, gY = federated._cos_grad(X, Y, G)
    f = lambda X_, Y_: (G * federated._cos_grad(X_, Y_, G)[0]).sum()  # noqa: E731
    h = 1e-6
    E = np.zeros_like(X); E[1, 2] = h
    assert abs((f(X + E, Y) - f(X - E, Y)) / (2 * h) - gX[1, 2]) < 1e-6
    E = np.zeros_like(Y); E[3, 0] = h
    assert abs((f(X, Y + E) - f(X, Y - E)) / (2 * h) - gY[3, 0]) < 1e-6


def test_log_sinkhorn_is_bistochastic():
    K = np.random.default_rng(0).uniform(-1, 1, (6, 6))
    P = federated._log_sinkhorn(K, 0.05, 500)
    assert np.allclose(P.sum(0), 1, atol=1e-3) and np.allclose(P.sum(1), 1, atol=1e-3)


def test_hybrid_runs(world):
    sites, mc, ev = _site_data(world, n=5)
    corpus = run.load(world)["corpus"].astype(float)
    f = federated.fit("fedplato+sot", sites, mc, corpus=corpus, lr=1e-3, sgd_rounds=3, anchor_weight=1e-3,
                      rng=np.random.default_rng(0))
    assert run.evaluate(f, *ev)["i2t_R@1"] > 0
