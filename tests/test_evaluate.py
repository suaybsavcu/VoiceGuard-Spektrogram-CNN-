"""Tests for the evaluation helpers in evaluate.py."""
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from evaluate import (
    apply_threshold,
    bootstrap_ci,
    brier_score,
    classification_metrics,
    collect_predictions,
    confusion_matrix,
    equal_error_rate,
    expected_calibration_error,
    format_confusion_matrix,
    misclassified_rows,
    roc_auc,
    roc_curve,
    save_errors_csv,
    save_roc_plot,
)
from infer import LABELS
from model import VoiceGuardNet


def test_confusion_matrix_counts():
    cm = confusion_matrix([0, 0, 1, 1, 1], [0, 1, 1, 1, 0])
    np.testing.assert_array_equal(cm, [[1, 1], [1, 2]])


def test_metrics_match_hand_computed_values():
    # true real: 1 correct, 1 -> fake ; true fake: 2 correct, 1 -> real
    cm = np.array([[1, 1], [1, 2]])
    m = classification_metrics(cm, LABELS)
    assert m["accuracy"] == pytest.approx(3 / 5)
    assert m["per_class"]["fake"]["precision"] == pytest.approx(2 / 3)
    assert m["per_class"]["fake"]["recall"] == pytest.approx(2 / 3)
    assert m["per_class"]["real"]["precision"] == pytest.approx(1 / 2)
    assert m["per_class"]["real"]["support"] == 2
    assert m["macro_f1"] == pytest.approx((0.5 + 2 / 3) / 2)


def test_metrics_handle_missing_class_without_division_error():
    cm = confusion_matrix([0, 0, 0], [0, 0, 0])
    m = classification_metrics(cm, LABELS)
    assert m["accuracy"] == 1.0
    assert m["per_class"]["fake"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}


def test_format_confusion_matrix_contains_labels_and_counts():
    text = format_confusion_matrix(np.array([[3, 1], [0, 4]]), LABELS)
    assert "real" in text and "fake" in text
    assert text.splitlines()[1].split()[1:] == ["3", "1"]


def test_collect_predictions_shapes():
    torch.manual_seed(0)
    model = VoiceGuardNet(mfcc_dim=40).eval()
    ds = TensorDataset(torch.randn(5, 1, 128, 126), torch.randn(5, 40), torch.tensor([0, 1, 0, 1, 1]))
    y_true, y_pred = collect_predictions(model, DataLoader(ds, batch_size=2))
    np.testing.assert_array_equal(y_true, [0, 1, 0, 1, 1])
    assert y_pred.shape == (5,)
    assert set(y_pred.tolist()) <= {0, 1}


def test_roc_auc_perfect_and_inverted_scores():
    y = [0, 0, 1, 1]
    assert roc_auc(y, [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert roc_auc(y, [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)


def test_roc_auc_matches_hand_computed_value_with_ties():
    # Pairs (pos, neg): 0.8>0.1, 0.8>0.4, 0.4==0.4 -> 0.5, 0.4>0.1  => 3.5 / 4
    y = [0, 0, 1, 1]
    scores = [0.1, 0.4, 0.4, 0.8]
    assert roc_auc(y, scores) == pytest.approx(3.5 / 4)


def test_roc_curve_starts_at_origin_and_ends_at_one():
    fpr, tpr, thr = roc_curve([0, 1, 0, 1, 1], [0.3, 0.7, 0.5, 0.2, 0.9])
    assert (fpr[0], tpr[0]) == (0.0, 0.0)
    assert (fpr[-1], tpr[-1]) == (1.0, 1.0)
    assert np.all(np.diff(fpr) >= 0) and np.all(np.diff(tpr) >= 0)
    assert np.isinf(thr[0])


def test_roc_requires_both_classes():
    with pytest.raises(ValueError):
        roc_auc([1, 1, 1], [0.2, 0.5, 0.9])


def test_collect_predictions_returns_fake_probabilities():
    torch.manual_seed(0)
    model = VoiceGuardNet(mfcc_dim=40).eval()
    ds = TensorDataset(torch.randn(4, 1, 128, 126), torch.randn(4, 40), torch.tensor([0, 1, 0, 1]))
    y_true, y_pred, y_score = collect_predictions(model, DataLoader(ds, batch_size=3), return_scores=True)
    assert y_score.shape == (4,)
    assert np.all((y_score >= 0) & (y_score <= 1))
    np.testing.assert_array_equal(y_pred, (y_score > 0.5).astype(int))


def test_save_roc_plot_writes_png(tmp_path):
    y, scores = [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]
    fpr, tpr, _ = roc_curve(y, scores)
    out = tmp_path / "roc.png"
    save_roc_plot(fpr, tpr, roc_auc(y, scores), str(out))
    assert out.exists()
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_eer_perfect_separation_is_zero():
    eer, thr = equal_error_rate([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert eer == pytest.approx(0.0)
    assert 0.2 < thr <= 0.8


def test_eer_inverted_scores_is_one():
    eer, _ = equal_error_rate([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])
    assert eer == pytest.approx(1.0)


def test_eer_hand_computed_crossing():
    # At threshold 0.6: fake missed = 1/2 (FNR 0.5), real flagged = 1/2 (FPR 0.5).
    eer, thr = equal_error_rate([0, 0, 1, 1], [0.2, 0.6, 0.4, 0.9])
    assert eer == pytest.approx(0.5)
    assert thr in (0.4, 0.6, 0.9)


def test_eer_matches_fpr_fnr_on_random_scores():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(200, dtype=int), np.ones(200, dtype=int)]
    s = np.r_[rng.normal(0.4, 0.15, 200), rng.normal(0.6, 0.15, 200)]
    eer, _ = equal_error_rate(y, s)
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    # EER lies between the closest FPR/FNR pair on the curve.
    i = int(np.argmin(np.abs(fnr - fpr)))
    assert min(fpr[i], fnr[i]) - 0.01 <= eer <= max(fpr[i], fnr[i]) + 0.01
    assert 0.0 < eer < 0.5


def test_eer_requires_both_classes():
    with pytest.raises(ValueError):
        equal_error_rate([1, 1], [0.3, 0.7])


def test_apply_threshold_default_matches_argmax():
    torch.manual_seed(0)
    logits = torch.randn(32, 2)
    scores = torch.softmax(logits, dim=1)[:, 1].numpy()
    np.testing.assert_array_equal(apply_threshold(scores), logits.argmax(dim=1).numpy())


def test_apply_threshold_uses_greater_or_equal():
    scores = [0.1, 0.42, 0.5, 0.9]
    np.testing.assert_array_equal(apply_threshold(scores, 0.42), [0, 1, 1, 1])
    np.testing.assert_array_equal(apply_threshold(scores), [0, 0, 0, 1])


def test_apply_threshold_matches_infer_decide_label():
    from infer import decide_label
    scores = np.linspace(0, 1, 21)
    for thr in (None, 0.0, 0.3, 0.5, 1.0):
        expected = [decide_label(float(s), thr) for s in scores]
        np.testing.assert_array_equal(apply_threshold(scores, thr), expected)


def test_apply_threshold_rejects_out_of_range():
    with pytest.raises(ValueError):
        apply_threshold([0.5], 1.5)


def test_bootstrap_ci_contains_point_estimate_and_is_ordered():
    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(100, dtype=int), np.ones(100, dtype=int)]
    s = np.r_[rng.normal(0.4, 0.15, 100), rng.normal(0.6, 0.15, 100)]
    lo, hi = bootstrap_ci(y, s, roc_auc, n_resamples=200)
    assert 0.0 <= lo < hi <= 1.0
    assert lo <= roc_auc(y, s) <= hi


def test_bootstrap_ci_is_reproducible_with_seed():
    y, s = [0, 0, 0, 1, 1, 1], [0.1, 0.5, 0.3, 0.6, 0.4, 0.9]
    eer = lambda t, sc: equal_error_rate(t, sc)[0]
    assert bootstrap_ci(y, s, eer, n_resamples=50, seed=3) == bootstrap_ci(y, s, eer, n_resamples=50, seed=3)


def test_bootstrap_ci_perfect_separation_is_degenerate():
    lo, hi = bootstrap_ci([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], roc_auc, n_resamples=100)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)


def test_bootstrap_ci_rejects_bad_input():
    with pytest.raises(ValueError):
        bootstrap_ci([1, 1, 1], [0.2, 0.5, 0.9], roc_auc)
    with pytest.raises(ValueError):
        bootstrap_ci([0, 1], [0.2, 0.9], roc_auc, n_resamples=0)
    with pytest.raises(ValueError):
        bootstrap_ci([0, 1], [0.2, 0.9], roc_auc, confidence=1.0)


def test_brier_score_hand_computed():
    assert brier_score([0, 1], [0.0, 1.0]) == pytest.approx(0.0)
    assert brier_score([0, 1], [0.5, 0.5]) == pytest.approx(0.25)
    # (0.2^2 + 0.4^2) / 2
    assert brier_score([0, 1], [0.2, 0.6]) == pytest.approx(0.1)


def test_brier_score_rejects_bad_input():
    with pytest.raises(ValueError):
        brier_score([0, 1], [0.5])
    with pytest.raises(ValueError):
        brier_score([], [])


def test_ece_zero_when_calibrated_and_hand_computed_otherwise():
    # Bin [0.2, 0.3): mean score 0.25, 1 of 4 fake -> calibrated.
    y = [1, 0, 0, 0]
    assert expected_calibration_error(y, [0.25] * 4) == pytest.approx(0.0)
    # Overconfident: all scored 0.9 but only half are fake -> |0.5 - 0.9| = 0.4
    assert expected_calibration_error([0, 1, 0, 1], [0.9] * 4) == pytest.approx(0.4)
    # Two bins, weighted: bin0 {0.05: label 0} -> 0.05 ; bin9 {1.0: label 1, 1.0: label 0} -> 0.5
    assert expected_calibration_error([0, 1, 0], [0.05, 1.0, 1.0]) == pytest.approx((0.05 + 2 * 0.5) / 3)


def test_ece_rejects_bad_input():
    with pytest.raises(ValueError):
        expected_calibration_error([0, 1], [0.5, 0.5], n_bins=0)
    with pytest.raises(ValueError):
        expected_calibration_error([], [])


def test_misclassified_rows_lists_only_errors_most_confident_first():
    paths = ["a.wav", "b.wav", "c.wav", "d.wav"]
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 0, 1]
    y_score = [0.1, 0.6, 0.05, 0.9]
    rows = misclassified_rows(paths, y_true, y_pred, y_score)
    assert [r["path"] for r in rows] == ["c.wav", "b.wav"]  # 0.95 confident real vs 0.6 fake
    assert rows[0] == {"path": "c.wav", "true": "fake", "pred": "real",
                       "fake_proba": 0.05, "confidence": 0.95}
    assert rows[1] == {"path": "b.wav", "true": "real", "pred": "fake",
                       "fake_proba": 0.6, "confidence": 0.6}


def test_misclassified_rows_rejects_length_mismatch():
    with pytest.raises(ValueError):
        misclassified_rows(["a.wav"], [0, 1], [0, 1], [0.1, 0.9])


def test_save_errors_csv_creates_folder(tmp_path):
    out = tmp_path / "reports" / "errors.csv"
    save_errors_csv([{"path": "x.wav", "true": "fake", "pred": "real",
                      "fake_proba": 0.2, "confidence": 0.8}], str(out))
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "path,true,pred,fake_proba,confidence"
    assert lines[1] == "x.wav,fake,real,0.2,0.8"
