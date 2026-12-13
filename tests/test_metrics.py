from __future__ import annotations

import pytest
import torch

from mineral_id.training.metrics import classification_metrics, size_bucket


def _logits(pred: list[int], k: int) -> torch.Tensor:
    out = torch.zeros(len(pred), k)
    out[torch.arange(len(pred)), torch.tensor(pred)] = 1.0
    return out


def test_metrics_match_hand_computed_values() -> None:
    # true: a a a b b c ; pred: a a b b a a  (c is never predicted)
    y = torch.tensor([0, 0, 0, 1, 1, 2])
    summary, rows = classification_metrics(
        _logits([0, 0, 1, 1, 0, 0], 3), y, ["a", "b", "c"], {"a": 300, "b": 60, "c": 10}
    )
    assert summary["accuracy"] == pytest.approx(3 / 6)
    # a: P=2/4 R=2/3 ; b: P=1/2 R=1/2 ; c: P=0 R=0
    assert summary["macro"]["precision"] == pytest.approx((0.5 + 0.5 + 0) / 3)
    assert summary["macro"]["recall"] == pytest.approx((2 / 3 + 0.5 + 0) / 3)
    assert summary["balanced_accuracy"] == summary["macro"]["recall"]
    assert summary["weighted"]["recall"] == pytest.approx(summary["accuracy"])
    assert summary["classes_never_predicted"] == 1
    assert summary["by_train_size"]["300+"]["accuracy"] == pytest.approx(2 / 3)
    assert summary["by_train_size"]["<50"]["accuracy"] == 0
    assert rows[0]["class"] == "a" and rows[-1]["f1"] == 0


def test_classes_without_validation_samples_do_not_count() -> None:
    summary, _ = classification_metrics(_logits([0, 1], 3), torch.tensor([0, 1]), "abc")
    assert summary["accuracy"] == 1.0
    assert summary["macro"]["f1"] == 1.0  # class c has no samples and is ignored


def test_size_bucket() -> None:
    assert [size_bucket(n) for n in (18, 50, 99, 100, 299, 300)] == [
        "<50", "50-99", "50-99", "100-299", "100-299", "300+",
    ]  # fmt: skip
