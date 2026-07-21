"""Extract the user-provided dataset archives into the raw data directory.

The datasets are assumed to already be present as zip archives (e.g. on
Google Drive, as uploaded by the user), rather than downloaded by this
module over the network. This module's job is purely to extract them into
the expected ``data/raw/<dataset>/`` layout and perform a light sanity
check on the result.
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Dict

from dr_reproduction.config.schemas import ArchivesConfig
from dr_reproduction.utils.logging_utils import get_logger

_logger = get_logger(__name__)


def extract_archive(archive_path: Path, destination_dir: Path, force: bool = False) -> Path:
    """Extract a single zip archive into a destination directory.

    Args:
        archive_path: Path to the ``.zip`` file to extract.
        destination_dir: Directory to extract into. Created if it does not
            already exist.
        force: If False (default) and ``destination_dir`` already exists
            and is non-empty, extraction is skipped (assumed already done)
            and a log message is emitted instead. If True, extraction
            proceeds regardless, overwriting any existing files with the
            same names.

    Returns:
        The ``destination_dir`` path, for convenience chaining.

    Raises:
        FileNotFoundError: If ``archive_path`` does not exist.
        zipfile.BadZipFile: If ``archive_path`` is not a valid zip archive.
    """
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    destination_dir.mkdir(parents=True, exist_ok=True)

    already_populated = any(destination_dir.iterdir())
    if already_populated and not force:
        _logger.info(
            "Destination %s already contains files; skipping extraction of %s "
            "(pass force=True to re-extract).",
            destination_dir,
            archive_path.name,
        )
        return destination_dir

    _logger.info("Extracting %s -> %s ...", archive_path.name, destination_dir)
    with zipfile.ZipFile(archive_path, "r") as zip_file:
        zip_file.extractall(destination_dir)
    _logger.info("Finished extracting %s.", archive_path.name)

    return destination_dir


def extract_all_archives(
    archives: ArchivesConfig,
    raw_root: Path,
    raw_subdirs: Dict[str, str],
    force: bool = False,
) -> Dict[str, Path]:
    """Extract all three project archives into their raw-data subdirectories.

    Args:
        archives: Archive path configuration (locations of the three zips).
        raw_root: Root directory under which each dataset gets its own
            subdirectory (typically ``paths.raw_root`` from the base
            config).
        raw_subdirs: Mapping from dataset name (matching the fields on
            ``archives``, e.g. "idrid_segmentation") to the subdirectory
            name to extract into under ``raw_root``.
        force: Passed through to :func:`extract_archive` for every archive.

    Returns:
        A mapping from dataset name to the directory it was extracted into.

    Raises:
        KeyError: If ``raw_subdirs`` references a dataset name that is not
            an attribute of ``archives``.
        FileNotFoundError: If any archive file does not exist (propagated
            from :func:`extract_archive`).
    """
    extracted_paths: Dict[str, Path] = {}
    for dataset_name, subdir_name in raw_subdirs.items():
        if not hasattr(archives, dataset_name):
            raise KeyError(
                f"No archive configured for dataset '{dataset_name}'. "
                f"Available archives: {list(vars(archives).keys())}"
            )
        archive_path = Path(getattr(archives, dataset_name))
        destination_dir = raw_root / subdir_name
        extracted_paths[dataset_name] = extract_archive(
            archive_path=archive_path,
            destination_dir=destination_dir,
            force=force,
        )
    return extracted_paths
