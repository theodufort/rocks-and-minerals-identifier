"""Label cleaning, class filtering and stratified splitting (pure Python, no I/O)."""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

_WS = re.compile(r"\s+")

# Names from the Minerals_type_images1 captions that are German or short forms of a
# species also present (or better known) under its English mineral name. Only exact
# synonyms: varieties such as agate or amethyst stay separate classes.
LABEL_ALIASES: dict[str, str] = {
    "analcim": "analcime",
    "antimonite": "stibnite",
    "cancrinit": "cancrinite",
    "cobaltin": "cobaltite",
    "elbait": "elbaite",
    "labrador": "labradorite",
    "nephritis": "nephrite",
    "scheelit": "scheelite",
    "vesuvian": "vesuvianite",
}

# Caption first words that are not a mineral: the species of these images is unknown.
JUNK_LABELS = frozenset({"credit"})


def normalize_label(raw: object) -> str:
    """Lowercase, trim, collapse whitespace and map known synonyms to one name.

    `None` becomes an empty string.
    """
    if raw is None:
        return ""
    label = _WS.sub(" ", str(raw)).strip().lower()
    return LABEL_ALIASES.get(label, label)


def is_suspicious_label(label: str) -> bool:
    """Labels that are almost certainly broken: empty, a leftover numeric class id, or a
    caption word that is not a mineral name."""
    return label == "" or label.isdigit() or label in JUNK_LABELS


@dataclass(frozen=True)
class ClassFilterReport:
    kept_classes: int
    dropped_classes: int
    kept_rows: int
    dropped_rows: int


def filter_rare_classes(
    labels: Sequence[str], min_per_class: int
) -> tuple[list[int], ClassFilterReport]:
    """Return the row indices whose class has at least `min_per_class` rows."""
    counts = Counter(labels)
    keep = {lab for lab, n in counts.items() if n >= min_per_class}
    indices = [i for i, lab in enumerate(labels) if lab in keep]
    report = ClassFilterReport(
        kept_classes=len(keep),
        dropped_classes=len(counts) - len(keep),
        kept_rows=len(indices),
        dropped_rows=len(labels) - len(indices),
    )
    return indices, report


def stratified_split(
    labels: Sequence[str], val_fraction: float, seed: int = 42
) -> tuple[list[int], list[int]]:
    """Split row indices so each class with >= 2 rows has at least one row in each part.

    Classes with a single row go to train only.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    by_class: dict[str, list[int]] = defaultdict(list)
    for i, lab in enumerate(labels):
        by_class[lab].append(i)

    rng = random.Random(seed)
    train: list[int] = []
    val: list[int] = []
    for lab in sorted(by_class):
        rows = by_class[lab]
        rng.shuffle(rows)
        if len(rows) < 2:
            train.extend(rows)
            continue
        n_val = min(max(1, round(len(rows) * val_fraction)), len(rows) - 1)
        val.extend(rows[:n_val])
        train.extend(rows[n_val:])
    train.sort()
    val.sort()
    return train, val


def build_label_maps(labels: Iterable[str]) -> tuple[list[str], dict[str, int]]:
    names = sorted(set(labels))
    return names, {name: i for i, name in enumerate(names)}
