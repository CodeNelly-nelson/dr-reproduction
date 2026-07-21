"""Build manifest CSVs for the three datasets used in this reproduction.

A "manifest" is a small CSV that records, per image: its path, its official
train/test split (as shipped by the dataset), the split we ourselves assign
(train/val/test), and any labels or lesion-presence flags. Manifests are the
only dataset artifact that is safe to version in Git (raw pixels are not);
every later stage (patch extraction, augmentation, training) reads from
these manifests rather than re-scanning the filesystem.

This module is written against the *actual* folder structures the datasets
ship with, which include spaces, periods, and lettered subfolders (e.g.
``"1. Original Images"/"a. Training Set"``) rather than a idealized flat
layout.

Paper correspondence
---------------------
- IDRiD segmentation dataset: Section 3.1 ("IDRiD dataset ... 81 images").
  The paper reports an 80/10/10 train/val/test split, which is not directly
  reconcilable with IDRiD's official 54-train/27-test boundary. Per the
  resolved assumption (see docs/assumptions_log.md), this module preserves
  the official 27-image test set and subdivides only the 54 official
  training images into train/val.
- IDRiD Disease Grading dataset: Section 3.1 ("516 images ... used for
  external validation"). The official 413/103 train/test split matches the
  paper's total exactly and is preserved as-is; a validation subset is
  carved out of the 413 official training images.
- APTOS 2019: Section 3.1 ("3662 fundus images"). APTOS ships no usable
  official validation/test split for this project (its ``test_images/``
  folder is an unlabeled Kaggle leaderboard set and is therefore ignored
  entirely). This module computes a stratified train/val/test split itself.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from dr_reproduction.config.schemas import BaseConfig, DatasetConfig, DatasetSplitConfig
from dr_reproduction.utils.logging_utils import get_logger

_logger = get_logger(__name__)

# Lesion subfolder names as they appear under
# "2. All Segmentation Groundtruths/{a. Training Set, b. Testing Set}/".
_LESION_SUBFOLDERS: Dict[str, str] = {
    "MA": "1. Microaneurysms",
    "HE": "2. Haemorrhages",
    "EX": "3. Hard Exudates",
    "SE": "4. Soft Exudates",
    "OD": "5. Optic Disc",
}


def _stratified_split_indices(
    labels: pd.Series,
    fractions: Dict[str, float],
    seed: int,
) -> pd.Series:
    """Assign each row to a split, stratified by its label.

    Within each label group, rows are shuffled (using ``seed``) and cut
    according to ``fractions``, so that class proportions are preserved
    across splits as closely as integer rounding allows.

    Args:
        labels: A Series of class labels, one per row to be split, indexed
            identically to the DataFrame being split.
        fractions: Mapping from split name (e.g. "train", "val", "test") to
            the fraction of each label group assigned to that split. Must
            sum to (approximately) 1.0.
        seed: Random seed controlling the shuffle, for reproducibility.

    Returns:
        A Series (same index as ``labels``) of split-name strings.

    Raises:
        ValueError: If ``fractions`` do not sum to approximately 1.0.
    """
    total_fraction = sum(fractions.values())
    if not (0.99 <= total_fraction <= 1.01):
        raise ValueError(f"Split fractions must sum to 1.0, got {total_fraction:.4f}.")

    rng = np.random.default_rng(seed)
    assigned = pd.Series(index=labels.index, dtype="object")

    split_names = list(fractions.keys())
    split_fracs = list(fractions.values())

    for _, group_index in labels.groupby(labels).groups.items():
        group_index = list(group_index)
        rng.shuffle(group_index)
        n = len(group_index)

        # Compute cumulative cut points, ensuring every row is assigned
        # even when integer rounding would otherwise drop the remainder.
        cut_points: List[int] = []
        cumulative = 0.0
        for frac in split_fracs[:-1]:
            cumulative += frac
            cut_points.append(round(cumulative * n))

        boundaries = [0] + cut_points + [n]
        for split_name, start, end in zip(split_names, boundaries[:-1], boundaries[1:]):
            assigned.loc[group_index[start:end]] = split_name

    return assigned


def _random_split_indices(
    row_ids: List[str],
    fractions: Dict[str, float],
    seed: int,
) -> Dict[str, str]:
    """Assign each row ID to a split via an unstratified random shuffle.

    Used when no meaningful class label exists to stratify by (e.g. the
    IDRiD segmentation dataset, which is a segmentation task without a
    per-image classification label).

    Args:
        row_ids: List of unique row identifiers to split.
        fractions: Mapping from split name to fraction of ``row_ids``
            assigned to that split. Must sum to approximately 1.0.
        seed: Random seed controlling the shuffle, for reproducibility.

    Returns:
        A dict mapping each row ID to its assigned split name.

    Raises:
        ValueError: If ``fractions`` do not sum to approximately 1.0.
    """
    total_fraction = sum(fractions.values())
    if not (0.99 <= total_fraction <= 1.01):
        raise ValueError(f"Split fractions must sum to 1.0, got {total_fraction:.4f}.")

    rng = np.random.default_rng(seed)
    shuffled = list(row_ids)
    rng.shuffle(shuffled)
    n = len(shuffled)

    split_names = list(fractions.keys())
    split_fracs = list(fractions.values())

    cut_points: List[int] = []
    cumulative = 0.0
    for frac in split_fracs[:-1]:
        cumulative += frac
        cut_points.append(round(cumulative * n))
    boundaries = [0] + cut_points + [n]

    assignment: Dict[str, str] = {}
    for split_name, start, end in zip(split_names, boundaries[:-1], boundaries[1:]):
        for row_id in shuffled[start:end]:
            assignment[row_id] = split_name
    return assignment


def build_idrid_segmentation_manifest(
    raw_root: Path,
    split_config: DatasetSplitConfig,
    seed: int,
) -> pd.DataFrame:
    """Build the manifest for the IDRiD lesion-segmentation dataset.

    Args:
        raw_root: Path to the unzipped ``idrid_segmentation`` directory,
            i.e. the directory directly containing ``"1. Original Images"``
            and ``"2. All Segmentation Groundtruths"``.
        split_config: Split configuration. ``strategy`` must be
            "official_locked": the official 27-image "Testing Set" is used
            directly as the "test" split, and the official 54-image
            "Training Set" is subdivided into "train"/"val" according to
            ``train_fraction`` / ``val_fraction``.
        seed: Random seed for the train/val subdivision.

    Returns:
        A DataFrame with one row per image, columns:
        ``image_id``, ``image_path``, ``official_split``, ``assigned_split``,
        and for each lesion type in {MA, HE, EX, SE, OD}: ``has_<TYPE>``
        (bool) and ``mask_path_<TYPE>`` (str or None).

    Raises:
        FileNotFoundError: If the expected "Original Images" subfolders are
            missing under ``raw_root``.
        ValueError: If ``split_config.strategy`` is not "official_locked".
    """
    if split_config.strategy != "official_locked":
        raise ValueError(
            "build_idrid_segmentation_manifest requires strategy="
            f"'official_locked', got {split_config.strategy!r}."
        )

    images_root = raw_root / "1. Original Images"
    masks_root = raw_root / "2. All Segmentation Groundtruths"

    official_subdirs = {"train": "a. Training Set", "test": "b. Testing Set"}
    for split_label, subdir_name in official_subdirs.items():
        if not (images_root / subdir_name).is_dir():
            raise FileNotFoundError(
                f"Expected '{subdir_name}' under {images_root}, but it was not found."
            )

    rows: List[Dict[str, object]] = []
    for official_split, subdir_name in official_subdirs.items():
        image_dir = images_root / subdir_name
        for image_path in sorted(image_dir.glob("IDRiD_*.jpg")):
            image_id = image_path.stem  # e.g. "IDRiD_01"
            row: Dict[str, object] = {
                "image_id": image_id,
                "image_path": str(image_path),
                "official_split": official_split,
            }
            for lesion_code, subfolder_name in _LESION_SUBFOLDERS.items():
                mask_path = masks_root / subdir_name / subfolder_name / f"{image_id}_{lesion_code}.tif"
                has_mask = mask_path.is_file()
                row[f"has_{lesion_code}"] = has_mask
                row[f"mask_path_{lesion_code}"] = str(mask_path) if has_mask else None
            rows.append(row)

    manifest = pd.DataFrame(rows)

    # Official test set -> "test" split directly, untouched.
    manifest["assigned_split"] = manifest["official_split"].map(
        {"test": "test", "train": None}
    )

    # Subdivide only the official training rows into train/val.
    training_mask = manifest["official_split"] == "train"
    training_ids = manifest.loc[training_mask, "image_id"].tolist()
    subdivision = _random_split_indices(
        row_ids=training_ids,
        fractions={"train": split_config.train_fraction, "val": split_config.val_fraction},
        seed=seed,
    )
    manifest.loc[training_mask, "assigned_split"] = manifest.loc[training_mask, "image_id"].map(
        subdivision
    )

    _logger.info(
        "Built IDRiD segmentation manifest: %d images (%d official train, %d official test).",
        len(manifest),
        int((manifest["official_split"] == "train").sum()),
        int((manifest["official_split"] == "test").sum()),
    )
    return manifest


def build_idrid_disease_grading_manifest(
    raw_root: Path,
    split_config: DatasetSplitConfig,
    seed: int,
) -> pd.DataFrame:
    """Build the manifest for the IDRiD Disease Grading (classification) dataset.

    Args:
        raw_root: Path to the unzipped ``idrid_disease_grading`` directory,
            i.e. the directory directly containing ``"1. Original Images"``
            and ``"2. Groundtruths"``.
        split_config: Split configuration. ``strategy`` must be
            "official_locked": the official 103-image "Testing Set" is used
            directly as the "test" split, and the official 413-image
            "Training Set" is subdivided into "train"/"val", stratified by
            DR grade, according to ``train_fraction`` / ``val_fraction``.
        seed: Random seed for the stratified train/val subdivision.

    Returns:
        A DataFrame with one row per image, columns: ``image_id``,
        ``image_path``, ``official_split``, ``assigned_split``, ``label``
        (integer DR grade, 0-4).

    Raises:
        FileNotFoundError: If the expected subfolders or label CSVs are
            missing under ``raw_root``.
        ValueError: If ``split_config.strategy`` is not "official_locked".
    """
    if split_config.strategy != "official_locked":
        raise ValueError(
            "build_idrid_disease_grading_manifest requires strategy="
            f"'official_locked', got {split_config.strategy!r}."
        )

    images_root = raw_root / "1. Original Images"
    labels_root = raw_root / "2. Groundtruths"

    official_subdirs = {"train": "a. Training Set", "test": "b. Testing Set"}
    label_csvs = {
        "train": "a. IDRiD_Disease Grading_Training Labels.csv",
        "test": "b. IDRiD_Disease Grading_Testing Labels.csv",
    }

    rows: List[Dict[str, object]] = []
    for official_split, subdir_name in official_subdirs.items():
        image_dir = images_root / subdir_name
        label_csv_path = labels_root / label_csvs[official_split]
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Expected directory not found: {image_dir}")
        if not label_csv_path.is_file():
            raise FileNotFoundError(f"Expected label CSV not found: {label_csv_path}")

        labels_df = pd.read_csv(label_csv_path)
        # The IDRiD label CSVs use an "Image name" column and a
        # "Retinopathy grade" column; be tolerant of minor whitespace
        # variation in column names across the two CSVs.
        labels_df.columns = [col.strip() for col in labels_df.columns]
        image_name_col = next(c for c in labels_df.columns if "image" in c.lower())
        grade_col = next(c for c in labels_df.columns if "retinopathy" in c.lower())
        label_lookup = dict(zip(labels_df[image_name_col], labels_df[grade_col]))

        for image_path in sorted(image_dir.glob("IDRiD_*.jpg")):
            image_id = image_path.stem
            if image_id not in label_lookup:
                _logger.warning(
                    "No label found for %s in %s; skipping.", image_id, label_csv_path
                )
                continue
            rows.append(
                {
                    "image_id": image_id,
                    "image_path": str(image_path),
                    "official_split": official_split,
                    "label": int(label_lookup[image_id]),
                }
            )

    manifest = pd.DataFrame(rows)

    manifest["assigned_split"] = manifest["official_split"].map(
        {"test": "test", "train": None}
    )

    training_mask = manifest["official_split"] == "train"
    training_subset = manifest.loc[training_mask]
    subdivision = _stratified_split_indices(
        labels=training_subset["label"],
        fractions={"train": split_config.train_fraction, "val": split_config.val_fraction},
        seed=seed,
    )
    manifest.loc[training_mask, "assigned_split"] = subdivision

    _logger.info(
        "Built IDRiD Disease Grading manifest: %d images (%d official train, %d official test).",
        len(manifest),
        int((manifest["official_split"] == "train").sum()),
        int((manifest["official_split"] == "test").sum()),
    )
    return manifest


def build_aptos_manifest(
    raw_root: Path,
    split_config: DatasetSplitConfig,
    seed: int,
) -> pd.DataFrame:
    """Build the manifest for the APTOS 2019 classification dataset.

    Only ``train.csv`` and ``train_images/`` are used. APTOS's
    ``test_images/`` folder is the unlabeled Kaggle competition leaderboard
    set (no ground-truth DR grade is available for it) and is intentionally
    ignored -- see module docstring.

    Args:
        raw_root: Path to the unzipped ``aptos2019`` directory, i.e. the
            directory directly containing ``train.csv`` and
            ``train_images/``.
        split_config: Split configuration. ``strategy`` must be
            "stratified_random": train/val/test are computed by this
            function, stratified by DR grade.
        seed: Random seed for the stratified split.

    Returns:
        A DataFrame with one row per image, columns: ``image_id``,
        ``image_path``, ``label`` (integer DR grade, 0-4), ``assigned_split``.

    Raises:
        FileNotFoundError: If ``train.csv`` or ``train_images/`` is missing
            under ``raw_root``.
        ValueError: If ``split_config.strategy`` is not "stratified_random".
    """
    if split_config.strategy != "stratified_random":
        raise ValueError(
            "build_aptos_manifest requires strategy='stratified_random', "
            f"got {split_config.strategy!r}."
        )

    train_csv_path = raw_root / "train.csv"
    train_images_dir = raw_root / "train_images"

    if not train_csv_path.is_file():
        raise FileNotFoundError(f"Expected label CSV not found: {train_csv_path}")
    if not train_images_dir.is_dir():
        raise FileNotFoundError(f"Expected image directory not found: {train_images_dir}")

    labels_df = pd.read_csv(train_csv_path)
    labels_df.columns = [col.strip().lower() for col in labels_df.columns]

    rows: List[Dict[str, object]] = []
    for _, record in labels_df.iterrows():
        image_id = str(record["id_code"])
        image_path = train_images_dir / f"{image_id}.png"
        if not image_path.is_file():
            _logger.warning("Labeled image %s not found on disk; skipping.", image_path)
            continue
        rows.append(
            {
                "image_id": image_id,
                "image_path": str(image_path),
                "label": int(record["diagnosis"]),
            }
        )

    manifest = pd.DataFrame(rows)
    manifest["assigned_split"] = _stratified_split_indices(
        labels=manifest["label"],
        fractions={
            "train": split_config.train_fraction,
            "val": split_config.val_fraction,
            "test": split_config.test_fraction,
        },
        seed=seed,
    )

    _logger.info("Built APTOS manifest: %d labeled images.", len(manifest))
    return manifest


def verify_manifest_integrity(
    manifest: pd.DataFrame,
    dataset_config: DatasetConfig,
    strict: bool = True,
) -> None:
    """Check a manifest's row count against the dataset's expected total.

    Args:
        manifest: The manifest DataFrame to check.
        dataset_config: The dataset's configuration, providing
            ``expected_total_images``.
        strict: If True, raise on mismatch. If False, only log a warning.
            Use ``strict=False`` sparingly (e.g. while iterating on a
            partial local copy of a dataset during development).

    Raises:
        ValueError: If ``strict`` is True and the manifest's row count does
            not match ``dataset_config.expected_total_images``.
    """
    if dataset_config.expected_total_images is None:
        return

    actual = len(manifest)
    expected = dataset_config.expected_total_images
    if actual != expected:
        message = (
            f"Manifest for '{dataset_config.name}' has {actual} rows, "
            f"expected {expected}. This usually means the archive was "
            "extracted incorrectly, or the dataset version differs from "
            "the one the paper used."
        )
        if strict:
            raise ValueError(message)
        _logger.warning(message)
    else:
        _logger.info(
            "Integrity check passed for '%s': %d images as expected.",
            dataset_config.name,
            actual,
        )


def build_all_manifests(
    base_config: BaseConfig,
    dataset_configs: Dict[str, DatasetConfig],
    strict_integrity_check: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Build, verify, and persist manifests for all configured datasets.

    Args:
        base_config: The project's base configuration (provides
            ``paths.raw_root`` and ``paths.manifests_root``, and ``seed``).
        dataset_configs: Mapping from dataset name to its
            :class:`DatasetConfig`, as returned by
            :func:`dr_reproduction.config.loader.load_dataset_config`.
        strict_integrity_check: Passed through to
            :func:`verify_manifest_integrity` for every dataset.

    Returns:
        A mapping from dataset name to its built manifest DataFrame.

    Raises:
        KeyError: If ``dataset_configs`` does not contain one of the three
            expected dataset names.
        FileNotFoundError: If a dataset's raw files are not found at the
            expected path (propagated from the per-dataset builder).
        ValueError: If a strict integrity check fails (propagated from
            :func:`verify_manifest_integrity`).
    """
    raw_root = Path(base_config.paths.raw_root)
    manifests_root = Path(base_config.paths.manifests_root)
    manifests_root.mkdir(parents=True, exist_ok=True)

    builders = {
        "idrid_segmentation": build_idrid_segmentation_manifest,
        "idrid_disease_grading": build_idrid_disease_grading_manifest,
        "aptos2019": build_aptos_manifest,
    }

    manifests: Dict[str, pd.DataFrame] = {}
    for dataset_name, builder in builders.items():
        if dataset_name not in dataset_configs:
            raise KeyError(f"Missing dataset config for required dataset '{dataset_name}'.")

        dataset_config = dataset_configs[dataset_name]
        dataset_raw_root = raw_root / dataset_config.raw_subdir

        manifest = builder(
            raw_root=dataset_raw_root,
            split_config=dataset_config.split,
            seed=base_config.seed,
        )
        verify_manifest_integrity(manifest, dataset_config, strict=strict_integrity_check)

        output_path = manifests_root / f"{dataset_name}_manifest.csv"
        manifest.to_csv(output_path, index=False)
        _logger.info("Wrote manifest for '%s' to %s.", dataset_name, output_path)

        manifests[dataset_name] = manifest

    return manifests
