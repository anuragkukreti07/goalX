"""Explicit, invertible pitch coordinate conversions used by real-data adapters.

GoalX canonical pitch coordinate convention (base stored representation):
- Units: metres
- Origin: top-left corner (0.0, 0.0)
- +x: toward the right goal line (0.0 -> pitch_length_m, typically 105.0)
- +y: toward the lower (bottom) touchline in standard top-down display
      (0.0 -> pitch_width_m, typically 68.0)

Base coordinates are NOT attack-direction normalized across periods.
"""

from __future__ import annotations

import numpy as np

TRANSFORM_DFL_TRACKING_TO_GOALX = "dfl_center_y_up_to_goalx_top_left_m"
TRANSFORM_DFL_EVENT_TO_GOALX = "dfl_bottom_left_y_up_to_goalx_top_left_m"
TRANSFORM_METRICA_TO_GOALX = "metrica_top_left_norm_to_goalx_top_left_m"

TRANSFORM_SPECS: dict[str, dict[str, object]] = {
    TRANSFORM_DFL_TRACKING_TO_GOALX: {
        "native_coordinate_system": "dfl_center_y_up_m",
        "native_unit": "m",
        "native_origin": "pitch_center",
        "native_x_direction": "right",
        "native_y_direction": "up_top_touchline",
        "reflection_applied": "y_axis_flip",
        "formula": "x_m = native_x + L/2; y_m = W/2 - native_y",
        "inverse_formula": "native_x = x_m - L/2; native_y = W/2 - y_m",
    },
    TRANSFORM_DFL_EVENT_TO_GOALX: {
        "native_coordinate_system": "dfl_bottom_left_y_up_m",
        "native_unit": "m",
        "native_origin": "bottom_left",
        "native_x_direction": "right",
        "native_y_direction": "up_top_touchline",
        "reflection_applied": "y_axis_flip",
        "formula": "x_m = native_x; y_m = W - native_y",
        "inverse_formula": "native_x = x_m; native_y = W - y_m",
    },
    TRANSFORM_METRICA_TO_GOALX: {
        "native_coordinate_system": "metrica_top_left_norm",
        "native_unit": "normalized_pitch",
        "native_origin": "top_left",
        "native_x_direction": "right",
        "native_y_direction": "down_bottom_touchline",
        "reflection_applied": "none",
        "formula": "x_m = native_x * L; y_m = native_y * W",
        "inverse_formula": "native_x = x_m / L; native_y = y_m / W",
    },
}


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
    if x_toward_right is None or y_toward_near_touchline is None:
        raise ValueError("Axis orientation must be established from calibration")
    gx = np.asarray(gx_m, dtype=float)
    gy = np.asarray(gy_m, dtype=float)
    x = gx - 52.5 if x_toward_right else 52.5 - gx
    y = gy - 34.0 if y_toward_near_touchline else 34.0 - gy
    return x, y


def dfl_tracking_to_goalx(x_m, y_m, *, pitch_length_m: float = 105.0, pitch_width_m: float = 68.0):
    """Convert DFL/IDSSE TRACAB centre-origin (+x right, +y up) metres to GoalX top-left metres."""
    x = np.asarray(x_m, dtype=float)
    y = np.asarray(y_m, dtype=float)
    return x + pitch_length_m / 2.0, pitch_width_m / 2.0 - y


def goalx_to_dfl_tracking(gx_m, gy_m, *, pitch_length_m: float = 105.0, pitch_width_m: float = 68.0):
    """Inverse of `dfl_tracking_to_goalx`."""
    gx = np.asarray(gx_m, dtype=float)
    gy = np.asarray(gy_m, dtype=float)
    return gx - pitch_length_m / 2.0, pitch_width_m / 2.0 - gy


def dfl_event_to_goalx(x_m, y_m, *, pitch_length_m: float = 105.0, pitch_width_m: float = 68.0):
    """Convert DFL/IDSSE event bottom-left (+x right, +y up) metres to GoalX top-left metres."""
    del pitch_length_m  # x is already measured from the left goal line in metres
    x = np.asarray(x_m, dtype=float)
    y = np.asarray(y_m, dtype=float)
    return x.copy(), pitch_width_m - y


def goalx_to_dfl_event(gx_m, gy_m, *, pitch_length_m: float = 105.0, pitch_width_m: float = 68.0):
    """Inverse of `dfl_event_to_goalx`."""
    del pitch_length_m
    gx = np.asarray(gx_m, dtype=float)
    gy = np.asarray(gy_m, dtype=float)
    return gx.copy(), pitch_width_m - gy


def metrica_to_goalx(x_norm, y_norm, *, pitch_length_m: float = 105.0, pitch_width_m: float = 68.0):
    """Convert Metrica normalized top-left [0,1]x[0,1] (+x right, +y down) to GoalX metres."""
    x = np.asarray(x_norm, dtype=float)
    y = np.asarray(y_norm, dtype=float)
    return x * pitch_length_m, y * pitch_width_m


def goalx_to_metrica(gx_m, gy_m, *, pitch_length_m: float = 105.0, pitch_width_m: float = 68.0):
    """Inverse of `metrica_to_goalx`."""
    gx = np.asarray(gx_m, dtype=float)
    gy = np.asarray(gy_m, dtype=float)
    return gx / pitch_length_m, gy / pitch_width_m
