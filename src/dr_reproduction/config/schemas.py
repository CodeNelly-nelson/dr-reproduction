"""Configuration schemas for the DR Reproduction project.

These dataclasses mirror the structure of `configs/*.yaml`. Loading a YAML
file through `ConfigLoader` (see `loader.py`) validates it against these
schemas, so a malformed or incomplete config fails fast at load time rather
than causing a confusing error deep inside a training loop.

Corresponds to project rule: "Configuration driven" and "every function must
include docstring, comments, type hints".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class PathsConfig:
    """Filesystem paths used throughout the project.

    All paths are resolved (variable substitution such as
    ``${paths.drive_root}`` expanded) by the time this object is
    constructed -- see `loader.py::_resolve_path_variables`.

    Attributes:
        drive_root: Root of the project on Google Drive (or a local
            equivalent for testing).
        data_root: Root directory for all dataset artifacts.
        raw_root: Directory holding unzipped, unmodified source datasets.
        interim_root: Directory holding intermediate artifacts (e.g.
            optic-disc-removed images, extracted patches before final
            resize).
        processed_root: Directory holding final, train-ready datasets.
        manifests_root: Directory holding manifest CSV files.
        checkpoints_root: Directory holding saved model weights.
        logs_root: Directory holding TensorBoard/CSV training logs.
        results_root: Directory holding figures, tables, and reports.
        experiments_root: Directory holding experiment tracking artifacts.
    """

    drive_root: str
    data_root: str
    raw_root: str
    interim_root: str
    processed_root: str
    manifests_root: str
    checkpoints_root: str
    logs_root: str
    results_root: str
    experiments_root: str


@dataclass(frozen=True)
class ArchivesConfig:
    """Locations of the raw dataset zip archives as uploaded by the user.

    Attributes:
        idrid_segmentation: Path to the IDRiD lesion-segmentation zip.
        idrid_disease_grading: Path to the IDRiD Disease Grading zip.
        aptos2019: Path to the APTOS 2019 Blindness Detection zip.
    """

    idrid_segmentation: str
    idrid_disease_grading: str
    aptos2019: str


@dataclass(frozen=True)
class SoftwareConfig:
    """Pinned software versions for reproducibility.

    Attributes:
        tensorflow_version: Exact TensorFlow version this project targets.
            NOT SPECIFIED IN THE PAPER -- pinned here as an explicit
            assumption for reproducibility (see docs/assumptions_log.md).
        python_version: Target Python version.
    """

    tensorflow_version: str
    python_version: str


@dataclass(frozen=True)
class LoggingConfig:
    """Logging behavior configuration.

    Attributes:
        level: Standard library logging level name (e.g. "INFO", "DEBUG").
        log_to_file: Whether to additionally write logs to a file under
            ``paths.logs_root``.
    """

    level: str = "INFO"
    log_to_file: bool = True


@dataclass(frozen=True)
class BaseConfig:
    """Top-level configuration object, mirroring `base_config.yaml`.

    Attributes:
        project_name: Human-readable project identifier.
        seed: Global random seed applied to Python, NumPy, and TensorFlow.
            NOT SPECIFIED IN THE PAPER -- fixed here as an explicit
            assumption for reproducibility.
        paths: Filesystem path configuration.
        archives: Raw dataset archive locations.
        software: Pinned software versions.
        logging: Logging configuration.
    """

    project_name: str
    seed: int
    paths: PathsConfig
    archives: ArchivesConfig
    software: SoftwareConfig
    logging: LoggingConfig = field(default_factory=LoggingConfig)


@dataclass(frozen=True)
class DatasetSplitConfig:
    """Train/validation/test split configuration for a single dataset.

    Attributes:
        strategy: One of {"official_locked", "stratified_random"}.
            "official_locked" means the dataset ships an official
            train/test boundary that must be preserved (e.g. IDRiD).
            "stratified_random" means we compute the split ourselves,
            stratified by class label (e.g. APTOS).
        train_fraction: Fraction of the *assignable* pool used for
            training. For "official_locked" datasets, this fraction
            applies only within the official training portion (to
            carve out a validation set), not the official test set.
        val_fraction: Fraction of the assignable pool used for
            validation.
        test_fraction: Fraction of the assignable pool used for
            testing. Ignored (must be 0.0) when strategy is
            "official_locked", since the official test set is used
            directly instead.
    """

    strategy: str
    train_fraction: float
    val_fraction: float
    test_fraction: float = 0.0

    def __post_init__(self) -> None:
        """Validate that fractions are sane.

        Raises:
            ValueError: If fractions are negative, or if a
                "stratified_random" split's fractions do not sum to
                (approximately) 1.0.
        """
        fractions = (self.train_fraction, self.val_fraction, self.test_fraction)
        if any(f < 0.0 for f in fractions):
            raise ValueError(f"Split fractions must be non-negative, got {fractions}")
        if self.strategy == "stratified_random":
            total = sum(fractions)
            if not (0.99 <= total <= 1.01):
                raise ValueError(
                    "For strategy='stratified_random', train/val/test fractions "
                    f"must sum to 1.0 (got {total:.4f})."
                )


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration for a single dataset's manifest generation.

    Attributes:
        name: Short identifier, e.g. "aptos2019", "idrid_segmentation",
            "idrid_disease_grading".
        raw_subdir: Subdirectory name under ``paths.raw_root`` where this
            dataset is unzipped.
        split: Train/val/test split configuration for this dataset.
        expected_total_images: Expected total image count, used as an
            integrity check after manifest generation (e.g. 3662 for
            APTOS, 81 for IDRiD segmentation, 516 for IDRiD Disease
            Grading).
    """

    name: str
    raw_subdir: str
    split: DatasetSplitConfig
    expected_total_images: Optional[int] = None
