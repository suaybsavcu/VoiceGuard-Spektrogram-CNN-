"""Tests for the reproducibility helpers in train.py."""
import pytest
import torch
from torch.utils.data import TensorDataset

from train import split_dataset


def _toy_dataset(n: int = 20) -> TensorDataset:
    return TensorDataset(torch.arange(n))


def test_split_sizes_follow_val_ratio():
    train_set, val_set = split_dataset(_toy_dataset(20), val_ratio=0.15, seed=0)
    assert len(val_set) == 3
    assert len(train_set) == 17


def test_same_seed_gives_same_split():
    a_train, _ = split_dataset(_toy_dataset(), seed=123)
    b_train, _ = split_dataset(_toy_dataset(), seed=123)
    assert list(a_train.indices) == list(b_train.indices)


def test_different_seed_changes_split():
    a_train, _ = split_dataset(_toy_dataset(), seed=1)
    b_train, _ = split_dataset(_toy_dataset(), seed=2)
    assert list(a_train.indices) != list(b_train.indices)


def test_invalid_val_ratio_raises():
    with pytest.raises(ValueError):
        split_dataset(_toy_dataset(), val_ratio=1.0)
