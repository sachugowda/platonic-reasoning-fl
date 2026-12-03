# FedPlato: federated few-pair alignment for Platonic Reasoning

Branch `fl-poc` of a fork of [platonic-reasoning](https://github.com/galilai-group/platonic-reasoning)
(Balestriero and LeCun, 2026). The original code is untouched; everything new is in `fl/`,
`tests/test_fl.py` and `notebooks/fedplato_kaggle.ipynb`.

## Problem

Platonic Reasoning fits one linear map from a frozen anchor (e.g. DINOv2) into a text JEPA's space, on
about ten pairs; only that map ever sees a pair. In a hospital network the pairs (an input and its
report) are the scarcest and most private data and are spread over sites, each acquiring inputs on its
own scanner. FedPlato fits that map across sites without moving any input, report or pair.

## Method (one or two rounds, no network trained, closed form)

1. **Site transform from unlabeled data.** Each site sends the moments (count, sum, sum of outer
   products) of its unlabeled anchor features; secure aggregation returns their sum. Each site then maps
   its features into the global frame:
   - `fedplato-global`: everyone uses the global (partial) whitening;
   - `fedplato-zca`: each site whitens with its own moments;
   - `fedplato-std`: each site standardises per dimension, then a global whitening;
   - `fedplato-ot`: each site applies the Gaussian optimal-transport map onto the global moments, then
     the global whitening; this undoes an acquisition shift exactly when it is affine with a symmetric
     positive linear part.
2. **One pair statistic per site.** Each site sends `sum_i a_i t_i^T` over its few pairs (unit vectors,
   so each pair contributes Frobenius norm at most 1); the server sums them and takes the map: the
   polar factor (`rot`) or the cross-moment itself (`cov`, the least-squares map when the anchor
   covariance is known from unlabeled data).
3. **Whitening strength** (`shrink`: covariance + shrink x mean eigenvalue) is chosen on validation
   pairs. `shrink -> inf` is the paper's centred rotation, so FedPlato contains it.
4. **Which items to label** (`--selection`): random, TypiClust per site, or `fed-typiclust`: k-FED
   clustering (local k-means, server clusters the centroids, then federated Lloyd rounds on cluster sums),
   and each global cluster is labelled by the site holding most of its mass, at its most typical member.

Baselines: `local` (each site alone), `paper-rot` (the paper's centred rotation on pooled pairs),
`ridge` (one-shot ridge from pair sufficient statistics only), `rotavg` (FedAvg of per-site rotations).

## First results on the synthetic world (`fl/synthetic.py`, not yet real data)

8 sites, label skew alpha = 0.5, five acquisition variants, test R@1 (image -> text), shrink chosen on
validation, 2 seeds:

| pairs/site, selection | local | rotavg | paper-rot | ridge | fedplato-global | fedplato-ot | fedplato-zca |
|---|---|---|---|---|---|---|---|
| 5, random | .04 | .19 | .69 | .61 | .77 | **.91** | .90 |
| 2, random | .01 | .03 | .23 | .23 | .23 | .31 | .31 |
| 2, fed-typiclust | .28 | .03 | .33 | .37 | .31 | .43 | **.49** |

- Pooling pair statistics is what makes ten pairs work; averaging rotations does not.
- Site transforms from unlabeled data remove most of the acquisition shift (caveat: the synthetic
  shifts are symmetric positive, which favours `fedplato-ot` by construction; real corruptions decide).
- Coordinated selection matters most when each site labels only one or two items.
- Full whitening hurts with few pairs (it inflates the anchor's nuisance directions; the paper's
  Theorem 3(ii)); partial whitening chosen on validation helps.
- **Record-level DP on the pair statistics is not viable at this scale**: with ~50 pairs, epsilon = 2
  noise over a d x k matrix swamps the signal (scores at chance). DP belongs on the unlabeled moments
  (thousands of records); the pairs are protected by secure aggregation, or by user/site-level DP with
  many more sites. Worth stating as a finding.

## Running

```bash
python -m pytest tests/test_fl.py                        # numpy only, seconds
python -m fl.synthetic /tmp/syn.npz                      # a synthetic features file
python -m fl.run --features /tmp/syn.npz --out res.csv --K 8 --pairs 2,5 \
    --site-variants clean,shift0,shift1,shift2,shift3 --selection random,typiclust,fed-typiclust --adim 0 --tdim 0
python -m fl.report res.csv                              # shrink chosen on validation, test reported
```

Real features: open `notebooks/fedplato_kaggle.ipynb` on Kaggle (GPU, Internet on, a Flickr30k dataset
attached). `fl.extract` writes DINOv2-B features of every image under each acquisition variant and the
Platonic JEPA embedding of every caption; the rest runs on CPU.
