"""Summarise a results CSV: choose the whitening strength on validation, report test.

    python -m fl.report results.csv [--metric i2t_R@1]
"""

import argparse

import pandas as pd

KEY = ["K", "alpha", "shift", "variants", "pairs_per_site", "selection", "eps", "method", "kind"]
# settings added later: kept apart when present (never chosen on validation)
EXTRA_KEY = ["clusters", "ot_reg", "anchor_rounds", "sgd_rounds", "adim", "tdim", "holdout", "corpus_mode", "teacher_weight"]


def best_by_val(d: pd.DataFrame, metric: str = "i2t_R@1") -> pd.DataFrame:
    key = KEY + [c for c in EXTRA_KEY if c in d]
    hp = ["shrink"] + [c for c in ("anchor_weight", "lr") if c in d]
    g = d.groupby(key + hp, dropna=False)[[f"val_{metric}", metric]].agg(["mean", "std"]).reset_index()
    g.columns = ["_".join(c).rstrip("_") for c in g.columns]
    i = g.groupby(key, dropna=False)[f"val_{metric}_mean"].idxmax()
    return g.loc[i]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--metric", default="i2t_R@1")
    a = p.parse_args(argv)
    b = best_by_val(pd.read_csv(a.csv), a.metric)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    t = b.pivot_table(index=["K", "alpha", "variants", "pairs_per_site", "eps", "selection"],
                      columns=["method", "kind"], values=f"{a.metric}_mean")
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
