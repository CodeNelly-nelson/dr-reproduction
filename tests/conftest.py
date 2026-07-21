"""Shared pytest fixtures: synthetic dataset trees mirroring the real layouts.

These fixtures build tiny, fake versions of the IDRiD segmentation, IDRiD
Disease Grading, and APTOS directory structures -- matching the exact
folder names (including spaces and periods) confirmed against the user's
real `tree` output -- so that manifest-building logic can be unit-tested
without needing the actual multi-gigabyte datasets present.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest


def _touch(path: Path) -> None:
    """Create an empty file at ``path``, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00")


@pytest.fixture()
def fake_idrid_segmentation_root(tmp_path: Path) -> Path:
    """Build a tiny synthetic IDRiD segmentation dataset tree.

    Mirrors the real structure: 4 training images (01-04) and 2 testing
    images (05-06), with partial lesion mask coverage (mimicking the real
    dataset's inconsistent per-lesion mask availability, e.g. not every
    image has a Soft Exudates mask).
    """
    root = tmp_path / "idrid_segmentation"
    images_root = root / "1. Original Images"
    masks_root = root / "2. All Segmentation Groundtruths"

    train_ids = ["IDRiD_01", "IDRiD_02", "IDRiD_03", "IDRiD_04"]
    test_ids = ["IDRiD_05", "IDRiD_06"]

    for image_id in train_ids:
        _touch(images_root / "a. Training Set" / f"{image_id}.jpg")
    for image_id in test_ids:
        _touch(images_root / "b. Testing Set" / f"{image_id}.jpg")

    lesion_subfolders = {
        "MA": "1. Microaneurysms",
        "HE": "2. Haemorrhages",
        "EX": "3. Hard Exudates",
        "SE": "4. Soft Exudates",
        "OD": "5. Optic Disc",
    }

    # Every train/test image has MA, HE, EX, OD masks, but only IDRiD_01
    # and IDRiD_05 have a Soft Exudates mask -- mirroring the real dataset's
    # partial SE coverage.
    for split_dir, ids in (("a. Training Set", train_ids), ("b. Testing Set", test_ids)):
        for image_id in ids:
            for lesion_code in ("MA", "HE", "EX", "OD"):
                subfolder = lesion_subfolders[lesion_code]
                _touch(masks_root / split_dir / subfolder / f"{image_id}_{lesion_code}.tif")
        # only the first ID in each split gets an SE mask
        first_id = ids[0]
        _touch(masks_root / split_dir / lesion_subfolders["SE"] / f"{first_id}_SE.tif")

    return root


@pytest.fixture()
def fake_idrid_disease_grading_root(tmp_path: Path) -> Path:
    """Build a tiny synthetic IDRiD Disease Grading dataset tree.

    6 training images (with labels covering multiple grades, to exercise
    stratification) and 3 testing images.
    """
    root = tmp_path / "idrid_disease_grading"
    images_root = root / "1. Original Images"
    labels_root = root / "2. Groundtruths"

    train_ids = ["IDRiD_001", "IDRiD_002", "IDRiD_003", "IDRiD_004", "IDRiD_005", "IDRiD_006"]
    train_labels = [0, 0, 1, 2, 2, 3]
    test_ids = ["IDRiD_001", "IDRiD_002", "IDRiD_003"]  # note: reuses filenames, different folder
    test_labels = [0, 1, 4]

    for image_id in train_ids:
        _touch(images_root / "a. Training Set" / f"{image_id}.jpg")
    for image_id in test_ids:
        _touch(images_root / "b. Testing Set" / f"{image_id}.jpg")

    train_csv = pd.DataFrame(
        {"Image name": train_ids, "Retinopathy grade": train_labels}
    )
    test_csv = pd.DataFrame(
        {"Image name": test_ids, "Retinopathy grade": test_labels}
    )
    labels_root.mkdir(parents=True, exist_ok=True)
    train_csv.to_csv(
        labels_root / "a. IDRiD_Disease Grading_Training Labels.csv", index=False
    )
    test_csv.to_csv(
        labels_root / "b. IDRiD_Disease Grading_Testing Labels.csv", index=False
    )

    return root


@pytest.fixture()
def fake_aptos_root(tmp_path: Path) -> Path:
    """Build a tiny synthetic APTOS dataset tree.

    10 labeled training images spanning all 5 DR grades (2 each), plus an
    unlabeled test set that should be ignored entirely by the manifest
    builder.
    """
    root = tmp_path / "aptos2019"
    train_images_dir = root / "train_images"
    test_images_dir = root / "test_images"

    train_ids = [f"train_{i:03d}" for i in range(10)]
    train_labels = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    for image_id in train_ids:
        _touch(train_images_dir / f"{image_id}.png")

    train_csv = pd.DataFrame({"id_code": train_ids, "diagnosis": train_labels})
    train_csv.to_csv(root / "train.csv", index=False)

    # Unlabeled leaderboard test set -- should never be read by the manifest
    # builder, but present here to confirm it is correctly ignored.
    test_ids = [f"test_{i:03d}" for i in range(3)]
    for image_id in test_ids:
        _touch(test_images_dir / f"{image_id}.png")
    pd.DataFrame({"id_code": test_ids}).to_csv(root / "test.csv", index=False)

    return root
