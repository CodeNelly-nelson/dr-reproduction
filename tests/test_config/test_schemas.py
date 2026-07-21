"""Tests for dr_reproduction.config.schemas."""

from __future__ import annotations

import pytest

from dr_reproduction.config.schemas import DatasetSplitConfig


def test_official_locked_does_not_require_fractions_sum_to_one() -> None:
    """official_locked splits only subdivide the training portion, so
    train_fraction + val_fraction need not sum to 1.0 (test_fraction is
    unused/ignored for this strategy)."""
    config = DatasetSplitConfig(
        strategy="official_locked", train_fraction=0.85, val_fraction=0.15
    )
    assert config.strategy == "official_locked"


def test_stratified_random_requires_fractions_sum_to_one() -> None:
    with pytest.raises(ValueError):
        DatasetSplitConfig(
            strategy="stratified_random",
            train_fraction=0.5,
            val_fraction=0.2,
            test_fraction=0.2,
        )


def test_stratified_random_accepts_valid_fractions() -> None:
    config = DatasetSplitConfig(
        strategy="stratified_random",
        train_fraction=0.7,
        val_fraction=0.15,
        test_fraction=0.15,
    )
    assert config.train_fraction + config.val_fraction + config.test_fraction == pytest.approx(
        1.0
    )


def test_negative_fraction_raises() -> None:
    with pytest.raises(ValueError):
        DatasetSplitConfig(strategy="official_locked", train_fraction=-0.1, val_fraction=0.15)
