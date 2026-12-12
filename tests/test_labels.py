from __future__ import annotations

from collections import Counter

import pytest

from mineral_id.data.labels import (
    LABEL_ALIASES,
    build_label_maps,
    filter_rare_classes,
    is_suspicious_label,
    normalize_label,
    stratified_split,
)


def test_normalize_label() -> None:
    assert normalize_label("  Lapis   Lazuli ") == "lapis lazuli"
    assert normalize_label(None) == ""
    assert normalize_label(11) == "11"


def test_normalize_label_maps_synonyms() -> None:
    assert normalize_label("Cancrinit") == "cancrinite"
    assert normalize_label("antimonite") == "stibnite"
    assert normalize_label("cancrinite") == "cancrinite"
    assert normalize_label("agate") == "agate"  # varieties are not merged
    for alias, name in LABEL_ALIASES.items():
        assert normalize_label(name) == name, f"{alias} -> {name} must not chain"


def test_junk_labels_are_suspicious() -> None:
    assert is_suspicious_label("credit")
    assert not is_suspicious_label("quartz")


def test_suspicious() -> None:
    assert is_suspicious_label("11")
    assert is_suspicious_label("")
    assert not is_suspicious_label("abenakiite-(ce)")


def test_filter_rare_classes() -> None:
    labels = ["a", "a", "a", "b", "c", "c"]
    idx, report = filter_rare_classes(labels, 2)
    assert idx == [0, 1, 2, 4, 5]
    assert report.kept_classes == 2
    assert report.dropped_rows == 1


def test_stratified_split_every_class_on_both_sides() -> None:
    labels = ["a"] * 10 + ["b"] * 2 + ["c"] * 1 + ["d"] * 50
    train, val = stratified_split(labels, 0.2, seed=0)
    assert sorted(train + val) == list(range(len(labels)))
    assert not set(train) & set(val)
    val_counts = Counter(labels[i] for i in val)
    train_counts = Counter(labels[i] for i in train)
    for lab in ("a", "b", "d"):
        assert val_counts[lab] >= 1
        assert train_counts[lab] >= 1
    assert val_counts["c"] == 0  # singleton stays in train
    assert val_counts["d"] == 10


def test_stratified_split_is_deterministic() -> None:
    labels = [str(i % 7) for i in range(200)]
    assert stratified_split(labels, 0.1, seed=3) == stratified_split(labels, 0.1, seed=3)


def test_stratified_split_rejects_bad_fraction() -> None:
    with pytest.raises(ValueError, match="val_fraction"):
        stratified_split(["a", "a"], 1.0)


def test_label_maps() -> None:
    names, mapping = build_label_maps(["b", "a", "b"])
    assert names == ["a", "b"]
    assert mapping == {"a": 0, "b": 1}
