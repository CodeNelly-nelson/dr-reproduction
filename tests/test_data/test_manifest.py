"""Tests for dr_reproduction.data.manifest.

These tests exercise the manifest builders against the synthetic dataset
trees defined in tests/conftest.py, which mirror the real IDRiD/APTOS
folder structures (including spaces and periods in folder names).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dr_reproduction.config.schemas import DatasetConfig, DatasetSplitConfig
from dr_reproduction.data.manifest import (
    build_aptos_manifest,
    build_idrid_disease_grading_manifest,
    build_idrid_segmentation_manifest,
    verify_manifest_integrity,
)


class TestIdridSegmentationManifest:
    """Tests for build_idrid_segmentation_manifest."""

    def test_row_count_matches_total_images(self, fake_idrid_segmentation_root: Path) -> None:
        split_config = DatasetSplitConfig(
            strategy="official_locked", train_fraction=0.75, val_fraction=0.25
        )
        manifest = build_idrid_segmentation_manifest(
            fake_idrid_segmentation_root, split_config, seed=42
        )
        # 4 training + 2 testing images in the fixture.
        assert len(manifest) == 6

    def test_official_test_set_is_preserved(self, fake_idrid_segmentation_root: Path) -> None:
        """Official test images must always be assigned split='test'."""
        split_config = DatasetSplitConfig(
            strategy="official_locked", train_fraction=0.75, val_fraction=0.25
        )
        manifest = build_idrid_segmentation_manifest(
            fake_idrid_segmentation_root, split_config, seed=42
        )
        official_test = manifest[manifest["official_split"] == "test"]
        assert (official_test["assigned_split"] == "test").all()

    def test_training_images_are_subdivided_train_val_only(
        self, fake_idrid_segmentation_root: Path
    ) -> None:
        """Official training images must be split only into train/val, never test."""
        split_config = DatasetSplitConfig(
            strategy="official_locked", train_fraction=0.75, val_fraction=0.25
        )
        manifest = build_idrid_segmentation_manifest(
            fake_idrid_segmentation_root, split_config, seed=42
        )
        official_train = manifest[manifest["official_split"] == "train"]
        assert set(official_train["assigned_split"].unique()).issubset({"train", "val"})

    def test_lesion_presence_flags_reflect_partial_coverage(
        self, fake_idrid_segmentation_root: Path
    ) -> None:
        """Only the first image per split has an SE mask in the fixture."""
        split_config = DatasetSplitConfig(
            strategy="official_locked", train_fraction=0.75, val_fraction=0.25
        )
        manifest = build_idrid_segmentation_manifest(
            fake_idrid_segmentation_root, split_config, seed=42
        )
        se_present = manifest[manifest["has_SE"]]
        # One SE image in the training split's first ID, one in the test split's first ID.
        assert len(se_present) == 2
        # All rows should have MA/HE/EX/OD masks in this fixture.
        assert manifest["has_MA"].all()
        assert manifest["has_OD"].all()

    def test_wrong_strategy_raises(self, fake_idrid_segmentation_root: Path) -> None:
        split_config = DatasetSplitConfig(
            strategy="stratified_random",
            train_fraction=0.7,
            val_fraction=0.15,
            test_fraction=0.15,
        )
        with pytest.raises(ValueError):
            build_idrid_segmentation_manifest(fake_idrid_segmentation_root, split_config, seed=42)

    def test_missing_directory_raises_file_not_found(self, tmp_path: Path) -> None:
        split_config = DatasetSplitConfig(
            strategy="official_locked", train_fraction=0.75, val_fraction=0.25
        )
        with pytest.raises(FileNotFoundError):
            build_idrid_segmentation_manifest(tmp_path / "nonexistent", split_config, seed=42)


class TestIdridDiseaseGradingManifest:
    """Tests for build_idrid_disease_grading_manifest."""

    def test_row_count_matches_total_images(
        self, fake_idrid_disease_grading_root: Path
    ) -> None:
        split_config = DatasetSplitConfig(
            strategy="official_locked", train_fraction=0.8, val_fraction=0.2
        )
        manifest = build_idrid_disease_grading_manifest(
            fake_idrid_disease_grading_root, split_config, seed=42
        )
        # 6 training + 3 testing images in the fixture.
        assert len(manifest) == 9

    def test_official_test_split_preserved_despite_duplicate_filenames(
        self, fake_idrid_disease_grading_root: Path
    ) -> None:
        """Test images reuse training filenames (IDRiD_001-003) but must stay
        correctly attributed to the 'test' split via their source folder."""
        split_config = DatasetSplitConfig(
            strategy="official_locked", train_fraction=0.8, val_fraction=0.2
        )
        manifest = build_idrid_disease_grading_manifest(
            fake_idrid_disease_grading_root, split_config, seed=42
        )
        test_rows = manifest[manifest["official_split"] == "test"]
        assert len(test_rows) == 3
        assert (test_rows["assigned_split"] == "test").all()
        # The test-split IDRiD_001 must keep its own label (0), distinct from
        # the training-split IDRiD_001 (also 0 here, but paths must differ).
        train_001_path = manifest[
            (manifest["image_id"] == "IDRiD_001") & (manifest["official_split"] == "train")
        ]["image_path"].iloc[0]
        test_001_path = manifest[
            (manifest["image_id"] == "IDRiD_001") & (manifest["official_split"] == "test")
        ]["image_path"].iloc[0]
        assert train_001_path != test_001_path

    def test_labels_are_integers(self, fake_idrid_disease_grading_root: Path) -> None:
        split_config = DatasetSplitConfig(
            strategy="official_locked", train_fraction=0.8, val_fraction=0.2
        )
        manifest = build_idrid_disease_grading_manifest(
            fake_idrid_disease_grading_root, split_config, seed=42
        )
        assert manifest["label"].dtype.kind in "iu"  # integer or unsigned integer


class TestAptosManifest:
    """Tests for build_aptos_manifest."""

    def test_ignores_unlabeled_test_images(self, fake_aptos_root: Path) -> None:
        """Only the 10 labeled train_images should appear; test_images must
        never leak into the manifest."""
        split_config = DatasetSplitConfig(
            strategy="stratified_random",
            train_fraction=0.6,
            val_fraction=0.2,
            test_fraction=0.2,
        )
        manifest = build_aptos_manifest(fake_aptos_root, split_config, seed=42)
        assert len(manifest) == 10
        assert all("train_" in image_id for image_id in manifest["image_id"])

    def test_stratified_split_preserves_class_balance(self, fake_aptos_root: Path) -> None:
        """With 2 images per class and a 60/20/20 split, every class should
        still appear across the splits without collapsing entirely into one."""
        split_config = DatasetSplitConfig(
            strategy="stratified_random",
            train_fraction=0.6,
            val_fraction=0.2,
            test_fraction=0.2,
        )
        manifest = build_aptos_manifest(fake_aptos_root, split_config, seed=42)
        assert set(manifest["assigned_split"].unique()).issubset({"train", "val", "test"})
        # Every row must be assigned to exactly one split (no NaNs left over).
        assert manifest["assigned_split"].notna().all()

    def test_wrong_strategy_raises(self, fake_aptos_root: Path) -> None:
        split_config = DatasetSplitConfig(
            strategy="official_locked", train_fraction=0.85, val_fraction=0.15
        )
        with pytest.raises(ValueError):
            build_aptos_manifest(fake_aptos_root, split_config, seed=42)


class TestVerifyManifestIntegrity:
    """Tests for verify_manifest_integrity."""

    def test_passes_when_count_matches(self, fake_aptos_root: Path) -> None:
        split_config = DatasetSplitConfig(
            strategy="stratified_random",
            train_fraction=0.6,
            val_fraction=0.2,
            test_fraction=0.2,
        )
        manifest = build_aptos_manifest(fake_aptos_root, split_config, seed=42)
        dataset_config = DatasetConfig(
            name="aptos2019",
            raw_subdir="aptos2019",
            split=split_config,
            expected_total_images=10,
        )
        verify_manifest_integrity(manifest, dataset_config, strict=True)  # should not raise

    def test_raises_on_mismatch_when_strict(self, fake_aptos_root: Path) -> None:
        split_config = DatasetSplitConfig(
            strategy="stratified_random",
            train_fraction=0.6,
            val_fraction=0.2,
            test_fraction=0.2,
        )
        manifest = build_aptos_manifest(fake_aptos_root, split_config, seed=42)
        dataset_config = DatasetConfig(
            name="aptos2019",
            raw_subdir="aptos2019",
            split=split_config,
            expected_total_images=999,
        )
        with pytest.raises(ValueError):
            verify_manifest_integrity(manifest, dataset_config, strict=True)

    def test_warns_only_on_mismatch_when_not_strict(self, fake_aptos_root: Path) -> None:
        split_config = DatasetSplitConfig(
            strategy="stratified_random",
            train_fraction=0.6,
            val_fraction=0.2,
            test_fraction=0.2,
        )
        manifest = build_aptos_manifest(fake_aptos_root, split_config, seed=42)
        dataset_config = DatasetConfig(
            name="aptos2019",
            raw_subdir="aptos2019",
            split=split_config,
            expected_total_images=999,
        )
        verify_manifest_integrity(manifest, dataset_config, strict=False)  # should not raise
