"""Turn the Indiana University chest X-ray collection (Open-i) into a Karpathy-style JSON for fl.extract.

    python -m fl.prep_iu --reports .../indiana_reports.csv --projections .../indiana_projections.csv \\
        --out /kaggle/working/iu_karpathy.json

One item per study (``uid``): its first frontal image and its report (findings + impression; the
"XXXX" de-identification marks are removed). Studies without a frontal image or with an empty report
are dropped. The split is by study, at random (seed 0): 10% test, 10% validation, the rest train. The
training reports double as the public text corpus, as the training captions do for Flickr30k.
"""

from __future__ import annotations

import argparse
import csv
import json
import re

import numpy as np


def clean(text: str) -> str:
    text = re.sub(r"X{2,}", " ", text or "")
    return re.sub(r"\s+", " ", text).strip()


def build(reports: str, projections: str, test=0.1, val=0.1, seed=0) -> list[dict]:
    frontal = {}
    with open(projections, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("projection", "").strip().lower() == "frontal":
                frontal.setdefault(row["uid"], row["filename"])
    items = []
    with open(reports, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            uid = row["uid"]
            text = clean(" ".join(clean(row.get(k, "")) for k in ("findings", "impression")))
            if uid in frontal and len(text) >= 10:
                # coarse label for a label-match metric: 0 = normal study, 1 = any finding ("Problems" column)
                label = int(row.get("Problems", "").strip().lower() != "normal")
                items.append({"uid": uid, "filename": frontal[uid], "sentences": [{"raw": text}], "label": label})
    items.sort(key=lambda m: int(m["uid"]) if m["uid"].isdigit() else m["uid"])
    perm = np.random.default_rng(seed).permutation(len(items))
    n_test, n_val = int(round(test * len(items))), int(round(val * len(items)))
    split = np.array(["train"] * len(items), dtype="<U5")
    split[perm[:n_test]] = "test"
    split[perm[n_test:n_test + n_val]] = "val"
    for m, s in zip(items, split):
        m["split"] = str(s)
    return items


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--reports", required=True)
    p.add_argument("--projections", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    items = build(a.reports, a.projections)
    json.dump({"images": items}, open(a.out, "w"))
    counts = {s: sum(m["split"] == s for m in items) for s in ("train", "val", "test")}
    distinct = len({m["sentences"][0]["raw"] for m in items})
    abnormal = sum(m["label"] for m in items)
    print(f"{len(items)} studies with a frontal image and a report ({distinct} distinct reports, "
          f"{abnormal} abnormal): {counts}")


if __name__ == "__main__":
    main()
