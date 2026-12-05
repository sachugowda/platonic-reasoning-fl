"""Extract anchor and text features once, on a GPU (Kaggle T4/P100 is enough).

    python -m fl.extract --karpathy-json /kaggle/input/.../dataset_flickr30k.json \\
        --images /kaggle/input/.../flickr30k_images --out /kaggle/working/feats_flickr30k.npz \\
        --variants clean,blur,jpeg,lowres,noise

Reads a Karpathy-split JSON (Flickr30k or COCO: ``images[].filename``, ``.split``, ``.sentences[].raw``).
Writes ``anchor__<variant>`` [N, 2d] (CLS and mean patch token of a frozen DINOv2, concatenated, as in
the paper's captioner), ``text`` [N, k] (the first caption through the Platonic JEPA, last-layer [CLS],
64 tokens), ``corpus`` [M, k] (every caption of the training images: the public text corpus), and
``split``. Each *variant* re-acquires every image under a fixed corruption, standing in for a
hospital's scanner; DINOv2 is trained to ignore colour jitter and greyscale, so the variants avoid
those (the paper's Appendix H).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import time

import numpy as np


def corrupt(img, variant: str, rng: np.random.Generator):
    from PIL import Image, ImageEnhance, ImageFilter

    if variant == "clean":
        return img
    if variant == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=3))
    if variant == "jpeg":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=8)
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    if variant == "lowres":
        w, h = img.size
        return img.resize((max(8, w // 5), max(8, h // 5)), Image.BILINEAR).resize((w, h), Image.BICUBIC)
    if variant == "noise":
        a = np.asarray(img, dtype=np.float32) + rng.normal(0, 30, (img.size[1], img.size[0], 3))
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if variant == "dark":
        return ImageEnhance.Contrast(ImageEnhance.Brightness(img).enhance(0.45)).enhance(0.6)
    raise ValueError(variant)


def read_karpathy(path: str, images_dir: str, limit: int | None):
    meta = json.load(open(path))["images"]
    index = {}
    for root, _, files in os.walk(images_dir):
        for f in files:
            index.setdefault(f, os.path.join(root, f))
    rows = []
    for m in meta:
        fp = index.get(m["filename"])
        if fp is None and "cocoid" in m:  # COCO 2017 copies name the same images by id only
            fp = index.get(f"{int(m['cocoid']):012d}.jpg")
        if fp is None:
            continue
        split = {"restval": "train"}.get(m["split"], m["split"])
        rows.append((fp, split, [s["raw"].strip() for s in m["sentences"]], int(m.get("label", -1))))
    print(f"{len(rows)} images found ({len(meta) - len(rows)} listed in the JSON but missing)", flush=True)
    if limit:
        keep = np.random.default_rng(0).permutation(len(rows))
        rows = [rows[i] for i in sorted(keep[:limit])]
        print(f"using a random subset of {len(rows)}", flush=True)
    return rows


def read_captions_csv(path: str, images_dir: str, limit: int | None, n_val=1014, n_test=1000):
    """Fallback for Kaggle copies without the Karpathy JSON: a CSV of (image, caption) rows, e.g.
    ``image,caption`` or Flickr30k's ``image_name| comment_number| comment``. The split is drawn at
    random (seed 0) with the Karpathy sizes, so scores are close to, not equal to, the paper's."""
    import csv

    first = open(path, encoding="utf-8").readline()
    delim = "|" if "|" in first else ","
    caps = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.reader(f, delimiter=delim):
            row = [c.strip() for c in row]
            if len(row) < 2 or row[0].lower() in ("image", "image_name"):
                continue
            caps.setdefault(row[0], []).append(row[-1])
    index = {}
    for root, _, files in os.walk(images_dir):
        for f in files:
            index.setdefault(f, os.path.join(root, f))
    names = sorted(n for n in caps if n in index)
    perm = np.random.default_rng(0).permutation(len(names))
    split = np.array(["train"] * len(names), dtype="<U5")
    split[perm[:n_test]] = "test"
    split[perm[n_test:n_test + n_val]] = "val"
    rows = [(index[n], s, caps[n]) for n, s in zip(names, split)]
    if limit:
        keep = np.random.default_rng(1).permutation(len(rows))[:limit]
        rows = [rows[i] for i in sorted(keep)]
    print(f"{len(rows)} images with captions", flush=True)
    return rows


def anchor_features(paths, variant, model_id, bs, workers, device, max_side=0):
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoImageProcessor, AutoModel

    proc = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, dtype=torch.float16 if device == "cuda" else torch.float32)
    model = model.to(device).eval()

    class DS(Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            img = Image.open(paths[i]).convert("RGB")
            if max_side:  # large scans (e.g. 2048 px X-rays): shrink first, so corruptions match Flickr's scale
                img.thumbnail((max_side, max_side))
            img = corrupt(img, variant, np.random.default_rng(i))
            return proc(images=img, return_tensors="pt")["pixel_values"][0]

    out = []
    with torch.inference_mode():
        for x in DataLoader(DS(), batch_size=bs, num_workers=workers):
            h = model(pixel_values=x.to(device, model.dtype)).last_hidden_state
            out.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float().cpu().numpy())
    return np.concatenate(out).astype(np.float16)


def text_features(texts, model_id, subfolder, bs, device, max_length=64, pool="cls"):
    import torch
    from transformers import AutoModel, AutoTokenizer

    kw = {"subfolder": subfolder} if subfolder else {}
    tok = AutoTokenizer.from_pretrained(model_id, **kw)
    model = AutoModel.from_pretrained(model_id, add_pooling_layer=False, **kw).to(device).eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), bs):
            b = tok(texts[i:i + bs], return_tensors="pt", truncation=True, max_length=max_length, padding=True).to(device)
            h = model(**b).last_hidden_state
            if pool == "mean":  # sentence-embedding models (sentence-transformers): mean over real tokens
                m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
                h = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            else:
                h = h[:, 0]
            out.append(h.float().cpu().numpy())
    return np.concatenate(out).astype(np.float16)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--karpathy-json", default="")
    p.add_argument("--captions-csv", default="", help="fallback when no Karpathy JSON is available")
    p.add_argument("--images", default="", help="image folder (not needed with --anchors-from)")
    p.add_argument("--text-pool", default="cls", choices=["cls", "mean"],
                   help="[CLS] token (default) or mean of token states (sentence-embedding models)")
    p.add_argument("--anchors-from", default="",
                   help="reuse the image features of this features file and embed only the texts (same JSON)")
    p.add_argument("--out", required=True)
    p.add_argument("--variants", default="clean,blur,jpeg,lowres,noise")
    p.add_argument("--anchor", default="facebook/dinov2-base")
    p.add_argument("--text", default="galilai-group/platonic-jepa-wiki-bert-l")
    p.add_argument("--text-subfolder", default="")
    p.add_argument("--no-corpus", action="store_true", help="skip embedding every training caption")
    p.add_argument("--limit", type=int, default=0, help="use a random subset of images (debugging)")
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-side", type=int, default=0, help="shrink images to this longest side first (0 = off)")
    p.add_argument("--max-length", type=int, default=64, help="text tokens kept (radiology reports: 128)")
    a = p.parse_args(argv)

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.karpathy_json:
        rows = read_karpathy(a.karpathy_json, a.images, a.limit or None)
    elif a.captions_csv:
        rows = read_captions_csv(a.captions_csv, a.images, a.limit or None)
    else:
        raise SystemExit("give --karpathy-json or --captions-csv")
    paths = [r[0] for r in rows]
    split = np.array([r[1] for r in rows])
    out = {"split": split}
    if any(len(r) > 3 and r[3] >= 0 for r in rows):  # optional coarse labels (IU X-ray: normal / abnormal)
        out["label"] = np.array([r[3] if len(r) > 3 else -1 for r in rows], dtype=np.int64)
    t0 = time.time()
    out["text"] = text_features([r[2][0] for r in rows], a.text, a.text_subfolder, 256, device, a.max_length, a.text_pool)
    if not a.no_corpus:
        corpus = [c for r in rows if r[1] == "train" for c in r[2]]
        out["corpus"] = text_features(corpus, a.text, a.text_subfolder, 256, device, a.max_length, a.text_pool)
    print(f"text done in {time.time() - t0:.0f}s", flush=True)
    if a.anchors_from:  # texts only: copy the image features (same items, same order)
        z = np.load(a.anchors_from)
        if not np.array_equal(z["split"].astype(str), split.astype(str)):
            raise SystemExit("--anchors-from was made from a different item list (split differs)")
        for k in z.files:
            if k.startswith("anchor__"):
                out[k] = z[k]
        np.savez(a.out, **out)
        json.dump({"anchor": f"copied from {a.anchors_from}", "text": a.text, "text_pool": a.text_pool,
                   "paths": paths, "captions": [r[2] for r in rows]}, open(a.out.rsplit(".", 1)[0] + ".json", "w"))
        print("wrote", a.out, {k: v.shape for k, v in out.items()})
        return
    for v in a.variants.split(","):
        t0 = time.time()
        out[f"anchor__{v}"] = anchor_features(paths, v, a.anchor, a.bs, a.workers, device, a.max_side)
        print(f"anchor {v} done in {time.time() - t0:.0f}s", flush=True)
        np.savez(a.out, **out)  # save after each variant, in case the session ends
    json.dump({"anchor": a.anchor, "text": a.text, "text_subfolder": a.text_subfolder, "text_pool": a.text_pool,
               "variants": a.variants,
               "paths": paths, "captions": [r[2] for r in rows]}, open(a.out.rsplit(".", 1)[0] + ".json", "w"))
    print("wrote", a.out, {k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main()
