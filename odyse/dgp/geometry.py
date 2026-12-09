"""Real item-feature geometry used by the controlled simulation (Sec. 5.1).

The simulation keeps the *items* (frozen image features + population score) real and
simulates the raters, so the same four disagreement regimes can be run on six image pools."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from odyse.types import Comparisons, SimulationWorld
from .simulation import DGPConfig, _standardize, generate_world, residualize_bank


@dataclass(frozen=True)
class RealGeometryConfig:
    dataset: str
    root: str = "data/processed"
    n_items: int = 500
    seed: int = 0
    rich_dim: int | None = None


@dataclass(frozen=True)
class LoadedGeometry:
    item_ids: tuple[str, ...]
    z0: np.ndarray
    rich: np.ndarray
    theta0: np.ndarray
    metadata: dict







def _row_map(path: Path) -> dict[str, int]:
    frame = pd.read_csv(path)
    return {str(item): int(row) for item, row in zip(frame["item_id"], frame["row_idx"])}


def _aligned_block(array_path: Path, index_path: Path,
                   item_ids: list[str]) -> np.ndarray:
    rows = _row_map(index_path)
    missing = [item for item in item_ids if item not in rows]
    if missing:
        raise ValueError(f"{array_path.name}: {len(missing)} selected items lack features")
    array = np.load(array_path, mmap_mode="r")
    return np.asarray(array[[rows[item] for item in item_ids]], dtype=float)


def _reduce_rich(rich: np.ndarray, config: RealGeometryConfig) -> np.ndarray:
    if config.rich_dim is None or rich.shape[1] <= config.rich_dim:
        return rich
    k = min(int(config.rich_dim), rich.shape[0] - 1, rich.shape[1])
    if k < 1:
        raise ValueError("rich_dim must leave at least one component")
    return PCA(n_components=k, svd_solver="full").fit_transform(rich)


def _deepdrid_geometry(config: RealGeometryConfig) -> LoadedGeometry:
    base = Path(config.root) / "deepdrid"
    items = pd.read_csv(base / "items.csv")
    feature_dir = base / "features"
    primary_rows = _row_map(feature_dir / "feature_index.csv")
    valid = items[
        items["item_id"].astype(str).isin(primary_rows)
        & np.isfinite(items["population_score"].astype(float))
    ].copy()
    if len(valid) < config.n_items:
        raise ValueError(f"DeepDRiD has only {len(valid)} valid items")
    rng = np.random.default_rng(config.seed)
    chosen = rng.choice(len(valid), config.n_items, replace=False)
    selected = valid.iloc[np.sort(chosen)]
    item_ids = selected["item_id"].astype(str).tolist()

    z0 = _aligned_block(feature_dir / "features_pca16.npy",
                        feature_dir / "feature_index.csv", item_ids)
    specs = [
        ("clip512", "features.npy", "feature_index.csv"),
        ("qwen", "features_qwen36.npy", "feature_index_qwen36.csv"),
        ("patch", "features_patch.npy", "features_patch_index.csv"),
        ("ctalign", "features_ctalign.npy", "features_ctalign_index.csv"),
    ]
    blocks = []
    dimensions = {}
    for name, array_name, index_name in specs:
        array_path, index_path = feature_dir / array_name, feature_dir / index_name
        if array_path.exists() and index_path.exists():
            block = _aligned_block(array_path, index_path, item_ids)
            blocks.append(block)
            dimensions[name] = int(block.shape[1])
    rich = _reduce_rich(np.column_stack(blocks), config)
    theta0 = selected["population_score"].to_numpy(float)
    return LoadedGeometry(
        tuple(item_ids), z0, rich, theta0,
        {"dataset": "deepdrid", "real_geometry": True,
         "rich_blocks": dimensions, "item_selection_seed": config.seed},
    )


def _para_tables(config: RealGeometryConfig):
    processed = Path(config.root) / "para"
    # Raw PARA annotations live next to the processed features: <data>/raw/para/annotation
    annotation = Path(config.root).parent / "raw" / "para" / "annotation"
    feature_dir = processed / "features"
    index = pd.read_csv(feature_dir / "feature_index.csv")
    ratings = pd.read_csv(
        annotation / "PARA-Images.csv",
        usecols=["imageName", "userId", "aestheticScore"],
    )
    feature_ids = set(index["item_id"].astype(str))
    ratings = ratings[ratings["imageName"].astype(str).isin(feature_ids)].copy()
    return feature_dir, index, ratings, annotation


def _select_para_ids(ratings: pd.DataFrame, n_items: int) -> list[str]:
    counts = ratings.groupby("imageName").size().sort_values(ascending=False, kind="stable")
    if len(counts) < n_items:
        raise ValueError(f"PARA has only {len(counts)} feature-aligned rated items")
    return counts.index.astype(str).tolist()[:n_items]


def _para_geometry(config: RealGeometryConfig) -> LoadedGeometry:
    feature_dir, _, ratings, _ = _para_tables(config)
    item_ids = _select_para_ids(ratings, config.n_items)
    z0 = _aligned_block(feature_dir / "features_pca16.npy",
                        feature_dir / "feature_index.csv", item_ids)
    rich = _reduce_rich(_aligned_block(feature_dir / "features.npy",
                          feature_dir / "feature_index.csv", item_ids), config)
    mean_score = ratings.groupby("imageName")["aestheticScore"].mean()
    theta0 = mean_score.reindex(item_ids).to_numpy(float)
    return LoadedGeometry(
        tuple(item_ids), z0, rich, theta0,
        {"dataset": "para", "real_geometry": True,
         "rich_blocks": {"clip512": int(rich.shape[1])},
         "selection": "most_rated"},
    )


def _generic_geometry(config: RealGeometryConfig, dataset: str) -> LoadedGeometry:
    """Load datasets with population MOS and aligned image features only."""
    base = Path(config.root) / dataset
    items = pd.read_csv(base / "items.csv")
    feature_dir = base / "features"
    rows = _row_map(feature_dir / "feature_index.csv")
    valid = items[items["item_id"].astype(str).isin(rows)].copy()
    score = pd.to_numeric(valid["population_score"], errors="coerce")
    valid = valid[np.isfinite(score)].copy()
    if len(valid) < config.n_items:
        raise ValueError(f"{dataset} has only {len(valid)} feature-aligned scored items")
    rng = np.random.default_rng(config.seed)
    selected = valid.iloc[np.sort(rng.choice(len(valid), config.n_items, replace=False))]
    item_ids = selected["item_id"].astype(str).tolist()
    z0 = _aligned_block(feature_dir / "features_pca16.npy", feature_dir / "feature_index.csv", item_ids)
    rich = _reduce_rich(_aligned_block(feature_dir / "features.npy", feature_dir / "feature_index.csv", item_ids), config)
    theta0 = selected["population_score"].to_numpy(float)
    return LoadedGeometry(tuple(item_ids), z0, rich, theta0, {
        "dataset": dataset, "real_geometry": True,
        "rich_blocks": {"clip512": int(rich.shape[1])},
        "item_selection_seed": config.seed,
    })


def load_real_geometry(config: RealGeometryConfig) -> LoadedGeometry:
    dataset = config.dataset.lower().replace("-", "").replace("_", "")
    if dataset == "deepdrid":
        return _deepdrid_geometry(config)
    if dataset == "para":
        return _para_geometry(config)
    aliases = {"fiqs": "fiqs", "koniq": "koniq", "koniq10k": "koniq",
               "ldct": "ldct", "livec": "livec", "livechallenge": "livec"}
    if dataset in aliases:
        return _generic_geometry(config, aliases[dataset])
    raise ValueError("dataset must be one of: deepdrid, para, fiqs, koniq, ldct, livec")


def generate_real_geometry_world(dgp: DGPConfig,
                                 real: RealGeometryConfig) -> SimulationWorld:
    loaded = load_real_geometry(real)
    actual = replace(
        dgp,
        n_items=len(loaded.item_ids),
        base_dim=loaded.z0.shape[1],
        rich_dim=loaded.rich.shape[1],
    )
    return generate_world(
        actual,
        geometry=(loaded.z0, loaded.rich, loaded.theta0),
        source_metadata={**loaded.metadata, "item_ids": list(loaded.item_ids)},
    )

