"""Tests for dr_reproduction.config.loader."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from dr_reproduction.config.loader import load_base_config, load_dataset_config


def _write_yaml(path: Path, content: dict) -> None:
    path.write_text(yaml.safe_dump(content), encoding="utf-8")


def test_load_base_config_resolves_path_variables(tmp_path: Path) -> None:
    """Nested ${paths.X} variables should fully resolve, including chains."""
    config_path = tmp_path / "base_config.yaml"
    _write_yaml(
        config_path,
        {
            "project_name": "test-project",
            "seed": 42,
            "paths": {
                "drive_root": "/fake/drive",
                "data_root": "${paths.drive_root}/data",
                "raw_root": "${paths.data_root}/raw",
                "interim_root": "${paths.data_root}/interim",
                "processed_root": "${paths.data_root}/processed",
                "manifests_root": "${paths.data_root}/manifests",
                "checkpoints_root": "${paths.drive_root}/checkpoints",
                "logs_root": "${paths.drive_root}/logs",
                "results_root": "${paths.drive_root}/results",
                "experiments_root": "${paths.drive_root}/experiments",
            },
            "archives": {
                "idrid_segmentation": "/fake/drive/idrid_seg.zip",
                "idrid_disease_grading": "/fake/drive/idrid_dg.zip",
                "aptos2019": "/fake/drive/aptos.zip",
            },
            "software": {"tensorflow_version": "2.15.0", "python_version": "3.11"},
        },
    )

    config = load_base_config(config_path)

    assert config.seed == 42
    assert config.paths.data_root == "/fake/drive/data"
    # This checks a *chained* substitution: raw_root depends on data_root,
    # which itself depends on drive_root.
    assert config.paths.raw_root == "/fake/drive/data/raw"


def test_load_base_config_missing_section_raises_keyerror(tmp_path: Path) -> None:
    """A config missing a required top-level section should fail fast."""
    config_path = tmp_path / "base_config.yaml"
    _write_yaml(config_path, {"project_name": "incomplete", "seed": 1})

    with pytest.raises(KeyError):
        load_base_config(config_path)


def test_load_base_config_missing_file_raises(tmp_path: Path) -> None:
    """Loading a nonexistent path should raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_base_config(tmp_path / "does_not_exist.yaml")


def test_load_dataset_config_parses_all_datasets(tmp_path: Path) -> None:
    """All three datasets should parse with their split configs intact."""
    config_path = tmp_path / "dataset_config.yaml"
    _write_yaml(
        config_path,
        {
            "datasets": {
                "aptos2019": {
                    "name": "aptos2019",
                    "raw_subdir": "aptos2019",
                    "expected_total_images": 3662,
                    "split": {
                        "strategy": "stratified_random",
                        "train_fraction": 0.7,
                        "val_fraction": 0.15,
                        "test_fraction": 0.15,
                    },
                },
                "idrid_segmentation": {
                    "name": "idrid_segmentation",
                    "raw_subdir": "idrid_segmentation",
                    "expected_total_images": 81,
                    "split": {
                        "strategy": "official_locked",
                        "train_fraction": 0.85,
                        "val_fraction": 0.15,
                    },
                },
            }
        },
    )

    datasets = load_dataset_config(config_path)

    assert set(datasets.keys()) == {"aptos2019", "idrid_segmentation"}
    assert datasets["aptos2019"].expected_total_images == 3662
    assert datasets["idrid_segmentation"].split.strategy == "official_locked"


def test_dataset_split_config_rejects_bad_stratified_fractions(tmp_path: Path) -> None:
    """A stratified_random split whose fractions don't sum to 1.0 must raise."""
    config_path = tmp_path / "dataset_config.yaml"
    _write_yaml(
        config_path,
        {
            "datasets": {
                "aptos2019": {
                    "name": "aptos2019",
                    "raw_subdir": "aptos2019",
                    "split": {
                        "strategy": "stratified_random",
                        "train_fraction": 0.5,
                        "val_fraction": 0.1,
                        "test_fraction": 0.1,
                    },
                }
            }
        },
    )

    with pytest.raises(ValueError):
        load_dataset_config(config_path)
