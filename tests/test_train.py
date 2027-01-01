"""Tests for the reproducibility helpers in train.py."""
import pytest
import torch
from torch.utils.data import TensorDataset

import json

from train import EarlyStopping, balanced_accuracy, balanced_class_weights, class_counts, save_history, split_dataset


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


class _LabeledDataset(TensorDataset):
    def __init__(self, labels):
        super().__init__(torch.arange(len(labels)))
        self.labels = list(labels)


def test_stratified_split_keeps_class_ratio_in_val():
    labels = [0] * 90 + [1] * 10  # imbalanced: 10% fake
    train_set, val_set = split_dataset(_LabeledDataset(labels), val_ratio=0.2, seed=0)
    val_labels = [labels[i] for i in val_set.indices]
    assert val_labels.count(0) == 18 and val_labels.count(1) == 2
    assert sorted(list(train_set.indices) + list(val_set.indices)) == list(range(100))


def test_stratified_split_is_reproducible_and_seed_dependent():
    ds = _LabeledDataset([0] * 30 + [1] * 30)
    a, _ = split_dataset(ds, seed=7)
    b, _ = split_dataset(ds, seed=7)
    c, _ = split_dataset(ds, seed=8)
    assert list(a.indices) == list(b.indices)
    assert list(a.indices) != list(c.indices)


def test_explicit_labels_override_and_must_match_length():
    ds = _toy_dataset(10)
    _, val_set = split_dataset(ds, val_ratio=0.2, seed=0, labels=[0] * 5 + [1] * 5)
    assert sorted(i // 5 for i in val_set.indices) == [0, 1]
    with pytest.raises(ValueError):
        split_dataset(ds, labels=[0, 1])


def test_class_counts():
    assert class_counts([0, 0, 1, 1, 1], [0, 2, 3]) == {"real": 1, "fake": 2}


def test_voice_dataset_exposes_labels_without_loading_audio(tmp_path):
    from dataset import VoiceDataset

    for folder, n in (("real", 2), ("fake", 3)):
        (tmp_path / folder).mkdir()
        for i in range(n):
            (tmp_path / folder / f"{i}.wav").write_bytes(b"")  # never decoded
    assert VoiceDataset(str(tmp_path)).labels == [0, 0, 1, 1, 1]


def test_balanced_class_weights_are_one_for_balanced_split():
    labels = [0, 0, 1, 1]
    assert balanced_class_weights(labels, range(4)).tolist() == [1.0, 1.0]


def test_balanced_class_weights_upweight_minority_class():
    labels = [0] * 9 + [1]
    weights = balanced_class_weights(labels, range(10))
    assert weights.tolist() == pytest.approx([10 / 18, 5.0])
    assert weights[1] / weights[0] == pytest.approx(9.0)


def test_balanced_class_weights_only_count_given_indices():
    labels = [0, 0, 0, 1, 1, 1]
    # indices 0, 1, 3 -> 2 real, 1 fake
    assert balanced_class_weights(labels, [0, 1, 3]).tolist() == pytest.approx([0.75, 1.5])


def test_balanced_class_weights_reject_missing_class():
    with pytest.raises(ValueError):
        balanced_class_weights([0, 0, 0], range(3))


def test_balanced_accuracy_exposes_majority_class_guessing():
    labels = [0] * 9 + [1]
    always_real = [0] * 10
    assert balanced_accuracy(always_real, labels) == pytest.approx(0.5)
    assert balanced_accuracy(labels, labels) == pytest.approx(1.0)


def test_balanced_accuracy_averages_per_class_recall():
    labels = [0, 0, 0, 0, 1, 1]
    preds = [0, 0, 0, 1, 1, 0]  # real recall 0.75, fake recall 0.5
    assert balanced_accuracy(preds, labels) == pytest.approx(0.625)


def test_balanced_accuracy_skips_missing_class_and_checks_lengths():
    assert balanced_accuracy([0, 1], [0, 0]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        balanced_accuracy([0], [0, 1])


def _optimizer(lr: float = 1e-3):
    return torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=lr)


def test_no_scheduler_keeps_lr_constant():
    from train import build_scheduler, current_lr, scheduler_step
    opt = _optimizer()
    sched = build_scheduler(opt, "none")
    assert sched is None
    for _ in range(5):
        scheduler_step(sched, 0.5)
    assert current_lr(opt) == pytest.approx(1e-3)


def test_plateau_scheduler_halves_lr_after_stalled_epochs():
    from train import build_scheduler, current_lr, scheduler_step
    opt = _optimizer()
    sched = build_scheduler(opt, "plateau", factor=0.5, patience=2)
    scheduler_step(sched, 0.6)  # best
    scheduler_step(sched, 0.7)  # improvement
    assert current_lr(opt) == pytest.approx(1e-3)
    scheduler_step(sched, 0.7)  # 1 bad epoch
    scheduler_step(sched, 0.65)  # 2 bad epochs
    assert current_lr(opt) == pytest.approx(1e-3)
    scheduler_step(sched, 0.65)  # 3rd bad epoch > patience -> reduce
    assert current_lr(opt) == pytest.approx(5e-4)


def test_cosine_scheduler_decays_to_zero():
    from train import build_scheduler, current_lr, scheduler_step
    opt = _optimizer()
    sched = build_scheduler(opt, "cosine", epochs=4)
    lrs = []
    for _ in range(4):
        opt.step()
        scheduler_step(sched, 0.0)
        lrs.append(current_lr(opt))
    assert lrs == sorted(lrs, reverse=True)
    assert lrs[1] == pytest.approx(5e-4)
    assert lrs[-1] == pytest.approx(0.0, abs=1e-12)


def test_unknown_scheduler_raises():
    from train import build_scheduler
    with pytest.raises(ValueError):
        build_scheduler(_optimizer(), "step")
