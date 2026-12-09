"""Frozen item features for ODySE (paper Sec. 5.1 "Datasets and representations").

OpenCLIP ViT-B/32 (LAION-2B) image embeddings (512-d, L2-normalised) plus a 16-d PCA
"base geometry". Dataset-agnostic: reads items.csv, writes features.

Outputs (in <out-dir>):
  features.npy          [N, 512] float32  (raw CLIP image embeddings, L2-normalized)
  feature_index.csv     row_idx,item_id   (row order of features.npy)
  features_pca16.npy    [N, 16]  float32  (PCA fit on the train split only)
  feature_manifest.json encoder/pca provenance

Run:
  python scripts/extract_features.py \
    --items data/processed/fiqs/items.csv \
    --out-dir data/processed/fiqs/features \
    --model ViT-B-32 --pretrained laion2b_s34b_b79k \
    --n-components 16 --batch-size 64 --device auto --seed 0
"""
import argparse, json, os
from pathlib import Path
import numpy as np
import pandas as pd


def _device(opt: str) -> str:
    import torch
    if opt == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return opt


def extract(items_csv, out_dir, model_name, pretrained, n_components, batch_size, device, seed):
    import torch, open_clip
    from PIL import Image

    items = pd.read_csv(items_csv)
    items = items[items["image_path"].notna()].reset_index(drop=True)
    dev = _device(device)
    print(f"[features] {len(items)} items | model {model_name}/{pretrained} | device {dev}", flush=True)

    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    model = model.to(dev).eval()
    dim = model.visual.output_dim

    feats = np.zeros((len(items), dim), dtype=np.float32)
    paths = items["image_path"].tolist()
    ok = 0
    with torch.no_grad():
        batch, idxs = [], []
        def flush():
            nonlocal ok
            if not batch:
                return
            x = torch.stack(batch).to(dev)
            e = model.encode_image(x).float()
            e = e / e.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            e = e.cpu().numpy()
            for k, row in zip(idxs, e):
                feats[k] = row; ok += 1
            batch.clear(); idxs.clear()
        for i, p in enumerate(paths):
            try:
                batch.append(preprocess(Image.open(p).convert("RGB"))); idxs.append(i)
            except Exception:
                continue
            if len(batch) >= batch_size:
                flush()
                if i % (batch_size * 25) == 0:
                    print(f"[features] {i}/{len(paths)}", flush=True)
        flush()
    print(f"[features] encoded {ok}/{len(paths)}", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    np.save(Path(out_dir) / "features.npy", feats)
    pd.DataFrame({"row_idx": range(len(items)), "item_id": items["item_id"]}).to_csv(
        Path(out_dir) / "feature_index.csv", index=False)

    # PCA fit on TRAIN split only, transform all (provenance recorded)
    from sklearn.decomposition import PCA
    train_mask = (items["split"] == "train").to_numpy()
    pca = PCA(n_components=n_components, random_state=seed)
    pca.fit(feats[train_mask] if train_mask.sum() >= n_components else feats)
    red = pca.transform(feats).astype(np.float32)
    np.save(Path(out_dir) / "features_pca16.npy", red)

    (Path(out_dir) / "feature_manifest.json").write_text(json.dumps({
        "model": model_name, "pretrained": pretrained, "device": dev,
        "raw_dim": int(dim), "n_items": int(len(items)), "encoded_ok": int(ok),
        "pca_components": int(n_components), "pca_fit_split": "train",
        "pca_fit_n": int(train_mask.sum()), "seed": int(seed),
        "explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
    }, indent=2))
    print(f"[features] saved features.npy {feats.shape}, features_pca16.npy {red.shape}; "
          f"PCA explains {pca.explained_variance_ratio_.sum():.3f} var", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="ViT-B-32")
    ap.add_argument("--pretrained", default="laion2b_s34b_b79k")
    ap.add_argument("--n-components", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    extract(a.items, a.out_dir, a.model, a.pretrained, a.n_components,
            a.batch_size, a.device, a.seed)
