"""Load and validate YAML configuration files into typed config objects.

This module is the single entry point for turning ``configs/*.yaml`` files
into the dataclasses defined in `schemas.py`. It performs two things beyond
plain YAML parsing:

1. **Variable substitution**: paths in ``base_config.yaml`` may reference
   other paths in the same file using ``${paths.some_key}`` syntax (e.g.
   ``data_root: "${paths.drive_root}/data"``). This keeps the config
   DRY -- change ``drive_root`` once and every derived path updates.
2. **Schema validation**: the raw parsed dict is passed into the
   dataclasses from `schemas.py`, which fail fast (via ``__post_init__``
   or a missing-key ``TypeError``) if the YAML is malformed or incomplete,
   rather than surfacing a confusing error deep inside a training loop.

Corresponds to project rule: "Configuration driven" -- all hyperparameters,
paths, and dataset settings must be loaded from YAML, never hardcoded.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Union

import yaml

from dr_reproduction.config.schemas import (
    ArchivesConfig,
    BaseConfig,
    DatasetConfig,
    DatasetSplitConfig,
    LoggingConfig,
    PathsConfig,
    SoftwareConfig,
)

# Matches "${paths.some_key}" style variable references inside string values.
_VARIABLE_PATTERN = re.compile(r"\$\{([a-zA-Z0-9_.]+)\}")


def _read_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    """Read and parse a YAML file into a plain Python dict.

    Args:
        path: Path to the YAML file.

    Returns:
        The parsed YAML content as a nested dict.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        yaml.YAMLError: If the file is not valid YAML.
    """
    resolved_path = Path(path)
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Config file not found: {resolved_path}")
    with resolved_path.open("r", encoding="utf-8") as handle:
        content = yaml.safe_load(handle)
    if content is None:
        return {}
    return content


def _lookup_variable(root: Dict[str, Any], dotted_key: str) -> str:
    """Resolve a dotted key (e.g. "paths.drive_root") within a nested dict.

    Args:
        root: The full parsed YAML dict (used as the resolution root).
        dotted_key: Dot-separated key path, e.g. "paths.drive_root".

    Returns:
        The string value found at that key path.

    Raises:
        KeyError: If any segment of the dotted key path is missing, or if
            the resolved value is not a string (nested substitution is not
            supported).
    """
    node: Any = root
    for segment in dotted_key.split("."):
        if not isinstance(node, dict) or segment not in node:
            raise KeyError(
                f"Variable '${{{dotted_key}}}' references missing key "
                f"'{segment}' while resolving config."
            )
        node = node[segment]
    if not isinstance(node, str):
        raise KeyError(
            f"Variable '${{{dotted_key}}}' must resolve to a string, "
            f"got {type(node).__name__}."
        )
    return node


def _resolve_path_variables(raw_config: Dict[str, Any], max_passes: int = 5) -> Dict[str, Any]:
    """Recursively substitute ``${a.b.c}`` variable references in string values.

    Substitution runs for multiple passes so that a variable which itself
    contains another variable (e.g. ``data_root`` referencing
    ``drive_root``, and ``raw_root`` referencing ``data_root``) resolves
    fully.

    Args:
        raw_config: The parsed YAML dict, prior to substitution.
        max_passes: Maximum number of substitution passes to attempt before
            giving up (guards against a variable reference cycle).

    Returns:
        A new dict with all resolvable ``${...}`` references substituted.

    Raises:
        ValueError: If unresolved variable references remain after
            ``max_passes`` iterations, which usually indicates a cyclic
            or missing reference.
    """

    def _substitute_in_value(value: Any, root: Dict[str, Any]) -> Any:
        if isinstance(value, str):
            def _replace(match: "re.Match[str]") -> str:
                return _lookup_variable(root, match.group(1))

            return _VARIABLE_PATTERN.sub(_replace, value)
        if isinstance(value, dict):
            return {key: _substitute_in_value(val, root) for key, val in value.items()}
        if isinstance(value, list):
            return [_substitute_in_value(item, root) for item in value]
        return value

    resolved = raw_config
    for _ in range(max_passes):
        resolved = _substitute_in_value(resolved, resolved)
        remaining = yaml.safe_dump(resolved)
        if not _VARIABLE_PATTERN.search(remaining):
            return resolved

    raise ValueError(
        "Unresolved '${...}' variable references remain after "
        f"{max_passes} substitution passes. Check for a cyclic or "
        "missing reference in the config."
    )


def load_base_config(path: Union[str, Path]) -> BaseConfig:
    """Load and validate ``base_config.yaml`` into a :class:`BaseConfig`.

    Args:
        path: Path to the base config YAML file.

    Returns:
        A validated, immutable :class:`BaseConfig` instance with all
        ``${...}`` path variables resolved.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        KeyError: If a required key is missing from the YAML.
        ValueError: If a variable reference cannot be resolved.
    """
    raw = _read_yaml(path)
    resolved = _resolve_path_variables(raw)

    try:
        paths = PathsConfig(**resolved["paths"])
        archives = ArchivesConfig(**resolved["archives"])
        software = SoftwareConfig(**resolved["software"])
        logging_cfg = LoggingConfig(**resolved.get("logging", {}))
    except KeyError as exc:
        raise KeyError(f"Missing required section in base config: {exc}") from exc

    return BaseConfig(
        project_name=resolved["project_name"],
        seed=int(resolved["seed"]),
        paths=paths,
        archives=archives,
        software=software,
        logging=logging_cfg,
    )


def load_dataset_config(path: Union[str, Path]) -> Dict[str, DatasetConfig]:
    """Load and validate ``dataset_config.yaml`` into per-dataset configs.

    Args:
        path: Path to the dataset config YAML file.

    Returns:
        A mapping from dataset name (e.g. "aptos2019") to its validated
        :class:`DatasetConfig`.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        KeyError: If a required key is missing from the YAML.
        ValueError: If a dataset's split fractions are invalid (see
            :meth:`DatasetSplitConfig.__post_init__`).
    """
    raw = _read_yaml(path)
    datasets_raw = raw.get("datasets", {})

    dataset_configs: Dict[str, DatasetConfig] = {}
    for dataset_name, dataset_dict in datasets_raw.items():
        try:
            split_config = DatasetSplitConfig(**dataset_dict["split"])
            dataset_configs[dataset_name] = DatasetConfig(
                name=dataset_dict["name"],
                raw_subdir=dataset_dict["raw_subdir"],
                split=split_config,
                expected_total_images=dataset_dict.get("expected_total_images"),
            )
        except KeyError as exc:
            raise KeyError(
                f"Missing required key in dataset config for '{dataset_name}': {exc}"
            ) from exc

    return dataset_configs
