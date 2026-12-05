"""Does each encoder see the coarse label on its own? A check before blaming the alignment.

    python -m fl.probe feats_iuxray_med.npz [more.npz ...]

For every features file with a ``label`` (IU X-ray: normal / abnormal), and for the image features
(clean variant) and the text features separately, after PCA to 256 dimensions fitted on the training
items:

- ``probe_bal_acc`` / ``probe_auc``: a logistic-regression probe trained on the training items, scored
  on the test items (balanced accuracy, chance 0.5; ROC AUC, chance 0.5);
- ``knn_label@1``: how often an item's nearest neighbour (cosine, among the test items, itself
  excluded) has the same label; chance is p^2 + (1 - p)^2 for an abnormal rate p.

If the image side sees the label and the text side does not (or the reverse), no map between them can
retrieve reports by label, and the encoder, not the alignment, is the problem.
"""

from __future__ import annotations

import sys

import numpy as np


def _pca(Xtr, X, r=256):
    mu = Xtr.mean(0)
    _, _, Vt = np.linalg.svd(Xtr - mu, full_matrices=False)
    return (X - mu) @ Vt[:r].T


def _unit(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def check(X, y, split):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    X = X.astype(np.float64)
    tr, te = split == "train", split == "test"
    Z = _pca(X[tr], X)
    sd = Z[tr].std(0) + 1e-12
    Z = Z / sd
    clf = LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced").fit(Z[tr], y[tr])
    p = clf.predict_proba(Z[te])[:, 1]
    U = _unit(Z[te] - Z[tr].mean(0))
    S = U @ U.T
    np.fill_diagonal(S, -np.inf)
    nn = S.argmax(1)
    return dict(probe_bal_acc=balanced_accuracy_score(y[te], p > 0.5), probe_auc=roc_auc_score(y[te], p),
                knn_label_at1=float((y[te][nn] == y[te]).mean()))


def main(paths):
    for path in paths:
        z = np.load(path)
        if "label" not in z.files:
            print(path, ": no labels, skipped")
            continue
        y, split = z["label"], z["split"].astype(str)
        ok = y >= 0
        y, split = y[ok], split[ok]
        p = y[split == "test"].mean()
        print(f"\n{path}\n  test items {int((split == 'test').sum())}, abnormal rate {p:.3f}, "
              f"kNN chance {p**2 + (1 - p)**2:.3f}")
        sides = {"image (clean)": z["anchor__clean"][ok], "text": z["text"][ok]}
        for name, X in sides.items():
            r = check(X, y, split)
            print(f"  {name:14s} probe balanced acc {r['probe_bal_acc']:.3f}   AUC {r['probe_auc']:.3f}   "
                  f"kNN label@1 {r['knn_label_at1']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
