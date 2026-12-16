"""Tests for the reproducibility helpers in train.py."""
import pytest
import torch
from torch.utils.data import TensorDataset

import json

from train import EarlyStopping, save_history, split_dataset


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


def test_early_stopping_triggers_after_patience():
    stopper = EarlyStopping(patience=2)
    assert stopper.step(0.5) is False
    assert stopper.step(0.6) is False  # improvement resets the counter
    assert stopper.step(0.6) is False  # 1 bad epoch
    assert stopper.step(0.55) is True  # 2 bad epochs -> stop


def test_early_stopping_disabled_with_zero_patience():
    stopper = EarlyStopping(patience=0)
    assert not any(stopper.step(0.1) for _ in range(10))


def test_early_stopping_rejects_negative_patience():
    with pytest.raises(ValueError):
        EarlyStopping(patience=-1)


def test_save_history_writes_json(tmp_path):
    path = tmp_path / "runs" / "history.json"
    history = [{"epoch": 1, "train_loss": 0.7, "val_acc": 0.5}]
    save_history(history, str(path))
    assert json.loads(path.read_text()) == history
