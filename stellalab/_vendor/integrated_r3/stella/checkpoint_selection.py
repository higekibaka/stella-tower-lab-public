"""Choose actual trained checkpoints using backend-independent metadata."""
from __future__ import annotations


def select_checkpoints(points, count, *, preserve_early_checkpoints=False,
                       prefer_first_four_checkpoints=False):
    """Return original rows, sorted by epoch, retaining all metadata.

    Rows provide ``epoch``, ``selection_score`` and ``val.label_regret``. Keep
    the metric best, requested early/last epochs, then spread remaining slots
    across the actual training span using the existing candidate-pool policy.
    """
    if not points:
        return []
    chosen = [min(points, key=lambda p: p["selection_score"])]
    if preserve_early_checkpoints:
        early_epochs = ((1, 2, 3, 4) if prefer_first_four_checkpoints else
                        (1, 2) if count > 3 else (1, 2, 4))
        for epoch in early_epochs:
            early = next((p for p in points if p["epoch"] == epoch), None)
            if early is not None and early not in chosen and len(chosen) < count:
                chosen.append(early)
    if prefer_first_four_checkpoints and len(chosen) < count:
        late = max(points, key=lambda p: p["epoch"])
        if late not in chosen:
            chosen.append(late)
    while len(chosen) < count:
        remaining = [p for p in points if p not in chosen]
        if not remaining:
            break
        if count > 3:
            chosen.append(max(remaining, key=lambda p: (
                min(abs(p["epoch"]-c["epoch"]) for c in chosen), -p["selection_score"])))
            continue
        separated = [p for p in remaining if min(abs(p["epoch"]-c["epoch"]) for c in chosen) >= 2]
        chosen.append(min(separated or remaining, key=lambda p: (p["val"]["label_regret"],
            -min(abs(p["epoch"]-c["epoch"]) for c in chosen))))
    return sorted(chosen, key=lambda p: p["epoch"])
