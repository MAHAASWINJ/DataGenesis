"""Classification metrics computed from the confusion matrix."""

from __future__ import annotations

from typing import Any

import numpy as np


def classification(y: np.ndarray, pred: np.ndarray, classes: int) -> dict[str, Any]:
    cm = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm).astype(float)
    support, predicted = cm.sum(1), cm.sum(0)
    recall = np.divide(tp, support, out=np.zeros(classes), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros(classes), where=predicted > 0)
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros(classes), where=total > 0)
    seen = support > 0          # classes absent from the evaluation data cannot be scored
    return {
        "accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "macro_f1": float(f1[seen].mean()) if seen.any() else 0.0,
        "macro_precision": float(precision[seen].mean()) if seen.any() else 0.0,
        "macro_recall": float(recall[seen].mean()) if seen.any() else 0.0,
        "precision": precision.round(4).tolist(), "recall": recall.round(4).tolist(), "f1": f1.round(4).tolist(),
        "support": support.tolist(), "confusion": cm.tolist(),
    }


def detection(flagged: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    tp = int((flagged & truth).sum())
    return {"flagged": int(flagged.sum()), "actual": int(truth.sum()),
            "precision": tp / max(int(flagged.sum()), 1), "recall": tp / max(int(truth.sum()), 1)}
