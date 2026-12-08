"""Walk-forward validation with purging.

A label built from a forward window overlaps the labels after it, so training
right up to the test block leaks the test set into training. The training
window therefore ends ``horizon`` samples before the test block starts
(Lopez de Prado, 2018). Indices are positions in time-ordered data.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

Split = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class WalkForward:
    """Rolling (or expanding) origin evaluation: train on the past, test on the next block."""

    train_size: int
    test_size: int
    horizon: int = 0
    step: int | None = None
    expanding: bool = False

    def split(self, n_samples: int) -> Iterator[Split]:
        step = self.step or self.test_size
        if min(self.train_size, self.test_size, step) <= 0:
            raise ValueError("sizes must be positive")
        start = self.train_size + self.horizon
        while start + self.test_size <= n_samples:
            train_end = start - self.horizon  # exclusive; last label ends before the test block starts
            train_start = 0 if self.expanding else train_end - self.train_size
            yield np.arange(train_start, train_end), np.arange(start, start + self.test_size)
            start += step


def assert_no_overlap(train: np.ndarray, test: np.ndarray, horizon: int) -> None:
    """Raise if any training label window intersects the test label window."""
    lo, hi = test.min(), test.max() + horizon
    bad = (train + horizon >= lo) & (train <= hi)
    if bad.any():
        raise AssertionError(f"{int(bad.sum())} training samples overlap the test window")
