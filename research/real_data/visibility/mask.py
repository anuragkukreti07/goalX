"""Pitch-space visibility masks; a simulation, not a camera projection."""

from __future__ import annotations


def inside_viewport(x_m, y_m, *, center_x_m, center_y_m, width_m, height_m):
    return (abs(x_m-center_x_m) <= width_m/2 and abs(y_m-center_y_m) <= height_m/2)


def mask_observations(frame_rows, viewport):
    """Return visible observations only; ground-truth rows remain caller-owned."""
    return [r for r in frame_rows if inside_viewport(
        r["pitch_x_m"], r["pitch_y_m"], **viewport)]
