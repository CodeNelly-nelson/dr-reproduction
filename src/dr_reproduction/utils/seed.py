"""Global random seed management.

Fixing seeds across every source of randomness (Python's ``random`` module,
NumPy, and TensorFlow) is required for reproducibility. The paper does not
specify a seed value (see docs/assumptions_log.md); this project fixes one
explicitly via configuration (see ``configs/base_config.yaml``) rather than
leaving it to each script's default.

TensorFlow is imported lazily inside :func:`set_global_seed` so that this
module -- and anything that imports it -- remains usable in environments
where TensorFlow is not (yet) installed, such as a lightweight local
development/testing setup.
"""

from __future__ import annotations

import random
from typing import Optional

import numpy as np

from dr_reproduction.utils.logging_utils import get_logger

_logger = get_logger(__name__)


def set_global_seed(seed: int, deterministic_ops: bool = False) -> None:
    """Set the random seed for Python, NumPy, and (if installed) TensorFlow.

    Args:
        seed: The seed value to apply everywhere.
        deterministic_ops: If True and TensorFlow is installed, additionally
            enable ``tf.config.experimental.enable_op_determinism()``. This
            can slow down training measurably, so it defaults to False and
            should only be turned on when exact bit-for-bit reproducibility
            is required (e.g. for debugging a suspected non-determinism
            bug), not for routine training runs.

    Raises:
        ValueError: If ``seed`` is negative, since a negative seed is not
            meaningful for any of the underlying libraries.
    """
    if seed < 0:
        raise ValueError(f"Seed must be non-negative, got {seed}.")

    random.seed(seed)
    np.random.seed(seed)
    _logger.info("Set Python and NumPy random seed to %d.", seed)

    try:
        import tensorflow as tf  # noqa: WPS433 (intentional local import)
    except ImportError:
        _logger.warning(
            "TensorFlow is not installed; skipped setting TensorFlow seed. "
            "This is expected in a lightweight local dev environment, but "
            "must NOT happen when actually training in Colab."
        )
        return

    tf.random.set_seed(seed)
    _logger.info("Set TensorFlow random seed to %d.", seed)

    if deterministic_ops:
        tf.config.experimental.enable_op_determinism()
        _logger.info("Enabled TensorFlow op-level determinism.")


def get_numpy_rng(seed: Optional[int] = None) -> np.random.Generator:
    """Create a NumPy random Generator for use in isolated, reproducible sampling.

    Prefer this over the legacy global ``np.random`` functions when the
    randomness needs to be independent of (and not disturbed by) other code
    that may also call NumPy's global random functions -- for example, when
    performing a stratified train/val/test split.

    Args:
        seed: Seed for the generator. If None, an unseeded (non-reproducible)
            generator is returned.

    Returns:
        A NumPy ``Generator`` instance.
    """
    return np.random.default_rng(seed)
