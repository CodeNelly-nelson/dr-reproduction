"""Tests for dr_reproduction.utils.seed."""

from __future__ import annotations

import random

import numpy as np
import pytest

from dr_reproduction.utils.seed import get_numpy_rng, set_global_seed


def test_set_global_seed_makes_python_random_reproducible() -> None:
    set_global_seed(42)
    first = [random.random() for _ in range(5)]
    set_global_seed(42)
    second = [random.random() for _ in range(5)]
    assert first == second


def test_set_global_seed_makes_numpy_random_reproducible() -> None:
    set_global_seed(123)
    first = np.random.rand(5)
    set_global_seed(123)
    second = np.random.rand(5)
    assert np.array_equal(first, second)


def test_set_global_seed_rejects_negative_seed() -> None:
    with pytest.raises(ValueError):
        set_global_seed(-1)


def test_get_numpy_rng_is_reproducible_with_seed() -> None:
    rng_a = get_numpy_rng(7)
    rng_b = get_numpy_rng(7)
    assert np.array_equal(rng_a.random(5), rng_b.random(5))


def test_get_numpy_rng_without_seed_returns_generator() -> None:
    rng = get_numpy_rng(None)
    assert isinstance(rng, np.random.Generator)
