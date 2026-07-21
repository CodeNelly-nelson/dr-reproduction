"""Tests for dr_reproduction.data.download."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from dr_reproduction.config.schemas import ArchivesConfig
from dr_reproduction.data.download import extract_all_archives, extract_archive


def _make_zip(path: Path, files: dict) -> None:
    """Create a zip archive at ``path`` containing ``files`` (name -> content)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zip_file:
        for name, content in files.items():
            zip_file.writestr(name, content)


def test_extract_archive_extracts_files(tmp_path: Path) -> None:
    archive_path = tmp_path / "sample.zip"
    _make_zip(archive_path, {"a.txt": "hello", "sub/b.txt": "world"})

    destination = tmp_path / "extracted"
    result = extract_archive(archive_path, destination)

    assert result == destination
    assert (destination / "a.txt").read_text() == "hello"
    assert (destination / "sub" / "b.txt").read_text() == "world"


def test_extract_archive_skips_if_already_populated(tmp_path: Path) -> None:
    archive_path = tmp_path / "sample.zip"
    _make_zip(archive_path, {"a.txt": "hello"})

    destination = tmp_path / "extracted"
    destination.mkdir()
    (destination / "existing.txt").write_text("already here")

    extract_archive(archive_path, destination, force=False)

    # Original file should remain; nothing from the zip should have been
    # extracted since the destination was already non-empty.
    assert (destination / "existing.txt").exists()
    assert not (destination / "a.txt").exists()


def test_extract_archive_force_reextracts(tmp_path: Path) -> None:
    archive_path = tmp_path / "sample.zip"
    _make_zip(archive_path, {"a.txt": "hello"})

    destination = tmp_path / "extracted"
    destination.mkdir()
    (destination / "existing.txt").write_text("already here")

    extract_archive(archive_path, destination, force=True)

    assert (destination / "a.txt").exists()


def test_extract_archive_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_archive(tmp_path / "does_not_exist.zip", tmp_path / "out")


def test_extract_all_archives(tmp_path: Path) -> None:
    seg_zip = tmp_path / "idrid_seg.zip"
    dg_zip = tmp_path / "idrid_dg.zip"
    aptos_zip = tmp_path / "aptos.zip"
    _make_zip(seg_zip, {"seg.txt": "seg"})
    _make_zip(dg_zip, {"dg.txt": "dg"})
    _make_zip(aptos_zip, {"aptos.txt": "aptos"})

    archives = ArchivesConfig(
        idrid_segmentation=str(seg_zip),
        idrid_disease_grading=str(dg_zip),
        aptos2019=str(aptos_zip),
    )
    raw_root = tmp_path / "raw"
    raw_subdirs = {
        "idrid_segmentation": "idrid_segmentation",
        "idrid_disease_grading": "idrid_disease_grading",
        "aptos2019": "aptos2019",
    }

    extracted = extract_all_archives(archives, raw_root, raw_subdirs)

    assert (extracted["idrid_segmentation"] / "seg.txt").exists()
    assert (extracted["idrid_disease_grading"] / "dg.txt").exists()
    assert (extracted["aptos2019"] / "aptos.txt").exists()


def test_extract_all_archives_unknown_dataset_raises(tmp_path: Path) -> None:
    archives = ArchivesConfig(
        idrid_segmentation=str(tmp_path / "a.zip"),
        idrid_disease_grading=str(tmp_path / "b.zip"),
        aptos2019=str(tmp_path / "c.zip"),
    )
    with pytest.raises(KeyError):
        extract_all_archives(archives, tmp_path / "raw", {"not_a_real_dataset": "x"})
