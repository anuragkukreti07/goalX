"""Explicit pitch coordinate conversions used by real-data adapters."""

from __future__ import annotations

import numpy as np


def soccertrack_to_goalx(x_m, y_m, *, x_toward_right: bool, y_toward_near_touchline: bool):
    """Convert centre-origin SoccerTrack metres to top-left-origin goalX metres.

    The dataset card defines the positive axis directions but not their relation
    to a chosen canonical attack direction. Callers must resolve those directions
    from match keypoints/calibration and pass them explicitly; this function does
    not guess or silently mirror coordinates.
    """
    if x_toward_right is None or y_toward_near_touchline is None:
        raise ValueError("Axis orientation must be established from calibration")
    x = np.asarray(x_m, dtype=float)
    y = np.asarray(y_m, dtype=float)
    gx = x + 52.5 if x_toward_right else 52.5 - x
    gy = 34.0 + y if y_toward_near_touchline else 34.0 - y
    return gx, gy


def goalx_to_soccertrack(gx_m, gy_m, *, x_toward_right: bool, y_toward_near_touchline: bool):
    gx = np.asarray(gx_m, dtype=float)
    gy = np.asarray(gy_m, dtype=float)
    x = gx - 52.5 if x_toward_right else 52.5 - gx
    y = gy - 34.0 if y_toward_near_touchline else 34.0 - gy
    return x, y
