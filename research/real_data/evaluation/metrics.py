"""Metric aggregation for held-out hidden-position intervals."""

from __future__ import annotations
import math
import numpy as np


def displacement_metrics(predictions):
    """Rows have predicted/true xy, horizon_s and grouping metadata."""
    errors = [math.hypot(r["pred_x"]-r["true_x"], r["pred_y"]-r["true_y"]) for r in predictions]
    final = {}
    for r, err in zip(predictions, errors):
        key = r.get("interval_id")
        final[key] = err
    return {"count": len(errors), "mean_displacement_m": float(np.mean(errors)) if errors else None,
            "final_displacement_m": float(np.mean(list(final.values()))) if final else None}
