# Data

The image datasets are **not redistributed**. The simulation keeps the *items* real (frozen features + a
population score per item) and simulates the raters, so you need, for each pool, an `items.csv` and frozen features.

## Expected layout (`--data-root data/processed`)

```
data/processed/<pool>/items.csv                       item_id, population_score, image_path, split, ...
data/processed/<pool>/features/features.npy           [N, 512]  OpenCLIP ViT-B/32 (LAION-2B), L2-normalised
data/processed/<pool>/features/features_pca16.npy     [N, 16]   PCA "base geometry"
data/processed/<pool>/features/feature_index.csv      row_idx, item_id
data/raw/para/annotation/PARA-Images.csv              PARA only: imageName, userId, aestheticScore
```

`<pool>` ∈ `para, koniq, livec, fiqs, deepdrid, ldct`.

| Pool | Source | `population_score` |
|---|---|---|
| PARA | Yang et al., CVPR 2022 | mean `aestheticScore` per image (items = 300 most-rated images) |
| KonIQ-10k | Hosu et al., TIP 2020 | MOS |
| LIVE Challenge | Ghadiyaram & Bovik, TIP 2016 | MOS |
| FIQS | Gong, Figshare 2025 | mean of six-doctor scores |
| DeepDRiD | Liu et al., Patterns 2022 | population quality score |
| LDCT-IQAC | Lee et al., MICCAI 2023 / MedIA 2025 | mean reader score |

## Building features

```bash
pip install -e ".[features]"
python scripts/extract_features.py --items data/processed/fiqs/items.csv \
       --out-dir data/processed/fiqs/features --model ViT-B-32 --pretrained laion2b_s34b_b79k
```

For every run the item pool is 300 images drawn with the run seed, the 512-d bank is reduced to 64 PCA components
and residualised against the 16-d base geometry (`odyse/dgp/simulation.py::residualize_bank`).

**DeepDRiD** additionally concatenates further pretrained feature blocks (`features_qwen36.npy`, `features_patch.npy`,
`features_ctalign.npy` with matching `*_index.csv`) before the PCA reduction (Supp. S2.2); the loader picks up
whichever blocks are present. With CLIP only, DeepDRiD results will deviate from the paper.

Without any data you can still run everything on synthetic item geometry: `python scripts/run_simulation.py --synthetic`.
