"""Parameterized projective broadcast camera geometry on the canonical GoalX pitch plane.

Canonical GoalX pitch coordinate convention:
- Origin: top-left (0, 0) in metres.
- +x: left goal line (0) toward right goal line (pitch_length_m, typically 105.0).
- +y: top touchline (0) toward bottom/near touchline (pitch_width_m, typically 68.0).
- Right-handed 3D extension: +z points downward into the ground, so a camera mounted
  at height `cam_height_m > 0` above the pitch plane sits at `z = -cam_height_m`.

Matrix convention:
- `H_pitch_to_img` (3x3) maps homogeneous pitch points `[x, y, 1]^T` to homogeneous
  normalized image coordinates `[u * w, v * w, w]^T`, where visible points satisfy
  `w > 0`, `u in [-1, 1]` (left to right), and `v in [-1, 1]` (top to bottom).
- `H_img_to_pitch = inv(H_pitch_to_img)` maps normalized image coordinates back onto
  the pitch plane `z = 0`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class ProjectiveCamera:
    """Transparent parameterized pinhole/PTZ camera over a planar pitch."""

    aim_x_m: float
    aim_y_m: float
    hfov_deg: float
    pitch_length_m: float = 105.0
    pitch_width_m: float = 68.0
    cam_x_m: float | None = None
    cam_y_m: float | None = None
    cam_height_m: float = 36.0
    aspect_ratio: float = 16.0 / 9.0
    roll_deg: float = 0.0

    def camera_position(self) -> np.ndarray:
        cx = (self.pitch_length_m / 2.0) if self.cam_x_m is None else float(self.cam_x_m)
        cy = (self.pitch_width_m + 26.0) if self.cam_y_m is None else float(self.cam_y_m)
        cz = -float(self.cam_height_m)
        return np.array([cx, cy, cz], dtype=np.float64)

    def validate_parameters(self) -> None:
        if not (5.0 <= self.hfov_deg <= 120.0):
            raise ValueError(f"hfov_deg must lie in [5, 120], got {self.hfov_deg}")
        if self.cam_height_m <= 1.0:
            raise ValueError(f"cam_height_m must be > 1.0 m, got {self.cam_height_m}")
        if self.aspect_ratio <= 0.1:
            raise ValueError(f"aspect_ratio must be positive, got {self.aspect_ratio}")
        if self.pitch_length_m <= 0.0 or self.pitch_width_m <= 0.0:
            raise ValueError("Pitch dimensions must be strictly positive")
        if not all(
            math.isfinite(v)
            for v in (self.aim_x_m, self.aim_y_m, self.hfov_deg, self.cam_height_m, self.roll_deg)
        ):
            raise ValueError("Camera parameters must be finite")

    def homography_pitch_to_img(self) -> np.ndarray:
        """Compute 3x3 homography H mapping pitch [x, y, 1]^T -> normalized image [u*w, v*w, w]^T."""
        self.validate_parameters()
        cam = self.camera_position()
        aim = np.array([self.aim_x_m, self.aim_y_m, 0.0], dtype=np.float64)

        forward = aim - cam
        f_norm = float(np.linalg.norm(forward))
        if f_norm < 1e-6:
            raise ValueError("Degenerate camera: aim point coincides with camera position")
        f = forward / f_norm

        world_down = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(world_down, f)
        r_norm = float(np.linalg.norm(right))
        if r_norm < 1e-6:
            raise ValueError("Degenerate camera: optical axis is vertical (nadir)")
        r = right / r_norm
        d = np.cross(f, r)
        d = d / float(np.linalg.norm(d))

        if abs(self.roll_deg) > 1e-9:
            rad = math.radians(self.roll_deg)
            c, s = math.cos(rad), math.sin(rad)
            r_rot = c * r + s * d
            d_rot = -s * r + c * d
            r, d = r_rot, d_rot

        R = np.vstack([r, d, f])  # right-handed SO(3)
        t = -R @ cam

        fx = 1.0 / math.tan(math.radians(self.hfov_deg) / 2.0)
        fy = fx * self.aspect_ratio
        K = np.diag([fx, fy, 1.0])

        # Planar homography for z = 0: H = K [r_col0, r_col1, t]
        H = K @ np.column_stack([R[:, 0], R[:, 1], t])
        validate_homography(H)
        return H

    def homography_img_to_pitch(self) -> np.ndarray:
        H = self.homography_pitch_to_img()
        H_inv = np.linalg.inv(H)
        validate_homography(H_inv)
        return H_inv

    def project_pitch_to_img(self, points_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project (N, 2) pitch points to (N, 2) normalized image coords and (N,) projective depths."""
        H = self.homography_pitch_to_img()
        return apply_homography(H, points_xy)

    def project_img_to_pitch(self, points_uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project (N, 2) normalized image coords to (N, 2) pitch coords and (N,) depths."""
        H_inv = self.homography_img_to_pitch()
        return apply_homography(H_inv, points_uv)

    def visible_ground_polygon(self, *, clip_to_pitch: bool = True) -> np.ndarray:
        """Map the 4 normalized viewport corners onto z=0, optionally clipped to [0, L]x[0, W].

        Returns an (M, 2) counter-clockwise polygon on the pitch plane. Raises ValueError if
        any viewport ray fails to intersect the ground plane in front of the camera.
        """
        H = self.homography_pitch_to_img()
        H_inv = np.linalg.inv(H)
        validate_homography(H_inv)

        corners_uv = np.array(
            [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
            dtype=np.float64,
        )
        # Verify positive camera-space depth for every projected corner
        pts_xy, w_inv = apply_homography(H_inv, corners_uv)
        if np.any(np.abs(w_inv) < 1e-9) or not np.all(np.isfinite(pts_xy)):
            raise ValueError("Degenerate camera viewport: corner ray parallel to ground plane")

        # Forward check ensures all 4 corners lie strictly in front of the camera (Z_c > 0)
        uv_roundtrip, w_fwd = apply_homography(H, pts_xy)
        if np.any(w_fwd <= 0.0):
            raise ValueError("Invalid camera frustum: viewport intersects above the horizon (w <= 0)")
        if float(np.max(np.abs(uv_roundtrip - corners_uv))) > 1e-5:
            raise ValueError("Ill-conditioned camera homography failed corner round-trip check")

        poly = ensure_ccw(pts_xy)
        if polygon_area(poly) < 1.0:
            raise ValueError("Degenerate camera frustum: polygon area < 1 m^2")

        if clip_to_pitch:
            poly = clip_polygon_to_rect(poly, 0.0, 0.0, self.pitch_length_m, self.pitch_width_m)
            if len(poly) < 3 or polygon_area(poly) < 1e-3:
                raise ValueError("Camera frustum does not intersect the pitch rectangle")
        return poly


def validate_homography(H: np.ndarray, *, max_cond: float = 1e8, min_det: float = 1e-12) -> None:
    """Raise ValueError on NaN, singular, or severely ill-conditioned 3x3 homography matrices."""
    H = np.asarray(H, dtype=np.float64)
    if H.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) homography, got shape {H.shape}")
    if not np.all(np.isfinite(H)):
        raise ValueError("Homography contains non-finite entries")
    det = abs(float(np.linalg.det(H)))
    if det < min_det:
        raise ValueError(f"Singular homography matrix (|det|={det:.3e})")
    cond = float(np.linalg.cond(H))
    if not math.isfinite(cond) or cond > max_cond:
        raise ValueError(f"Ill-conditioned homography matrix (cond={cond:.3e} > {max_cond:.1e})")


def apply_homography(H: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply 3x3 homography to (N, 2) points; return ((N, 2) projected, (N,) homogeneous w)."""
    validate_homography(H)
    pts = np.asarray(points, dtype=np.float64)
    single = pts.ndim == 1
    if single:
        pts = pts.reshape(1, 2)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) points, got {pts.shape}")
    homog = np.column_stack([pts, np.ones(len(pts), dtype=np.float64)])
    proj = homog @ H.T
    w = proj[:, 2]
    if np.any(np.abs(w) < 1e-12):
        raise ValueError("Projective division by zero (point lies on vanishing line)")
    xy = proj[:, :2] / w[:, None]
    if single:
        return xy[0], w[0:1]
    return xy, w


def polygon_area(poly: np.ndarray) -> float:
    """Compute unsigned area of a simple (M, 2) polygon via the shoelace formula."""
    poly = np.asarray(poly, dtype=np.float64)
    if len(poly) < 3:
        return 0.0
    x = poly[:, 0]
    y = poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def ensure_ccw(poly: np.ndarray) -> np.ndarray:
    """Ensure vertices are ordered consistently (positive signed shoelace area)."""
    poly = np.asarray(poly, dtype=np.float64)
    if len(poly) < 3:
        return poly
    x, y = poly[:, 0], poly[:, 1]
    signed = 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return poly if signed >= 0 else poly[::-1].copy()


def _clip_edge(poly: list[np.ndarray], inside_fn, intersect_fn) -> list[np.ndarray]:
    if not poly:
        return []
    out: list[np.ndarray] = []
    prev = poly[-1]
    prev_in = inside_fn(prev)
    for curr in poly:
        curr_in = inside_fn(curr)
        if curr_in:
            if not prev_in:
                out.append(intersect_fn(prev, curr))
            out.append(curr)
        elif prev_in:
            out.append(intersect_fn(prev, curr))
        prev, prev_in = curr, curr_in
    return out


def clip_polygon_to_rect(poly: np.ndarray, xmin: float, ymin: float, xmax: float, ymax: float) -> np.ndarray:
    """Exact Sutherland-Hodgman clipping of a polygon to axis-aligned [xmin, xmax] x [ymin, ymax]."""
    pts = [np.asarray(p, dtype=np.float64) for p in poly]

    def _ix_x(a: np.ndarray, b: np.ndarray, x_bound: float) -> np.ndarray:
        t = (x_bound - a[0]) / (b[0] - a[0])
        return np.array([x_bound, a[1] + t * (b[1] - a[1])], dtype=np.float64)

    def _ix_y(a: np.ndarray, b: np.ndarray, y_bound: float) -> np.ndarray:
        t = (y_bound - a[1]) / (b[1] - a[1])
        return np.array([a[0] + t * (b[0] - a[0]), y_bound], dtype=np.float64)

    pts = _clip_edge(pts, lambda p: p[0] >= xmin, lambda a, b: _ix_x(a, b, xmin))
    pts = _clip_edge(pts, lambda p: p[0] <= xmax, lambda a, b: _ix_x(a, b, xmax))
    pts = _clip_edge(pts, lambda p: p[1] >= ymin, lambda a, b: _ix_y(a, b, ymin))
    pts = _clip_edge(pts, lambda p: p[1] <= ymax, lambda a, b: _ix_y(a, b, ymax))
    if not pts:
        return np.empty((0, 2), dtype=np.float64)
    return ensure_ccw(np.vstack(pts))


def points_in_polygon(points_xy: np.ndarray, polygon: np.ndarray, *, eps: float = 1e-9) -> np.ndarray:
    """Vectorized exact point-in-convex-polygon test (inclusive of boundary within `eps`)."""
    pts = np.asarray(points_xy, dtype=np.float64)
    single = pts.ndim == 1
    if single:
        pts = pts.reshape(1, 2)
    poly = ensure_ccw(np.asarray(polygon, dtype=np.float64))
    if len(poly) < 3:
        res = np.zeros(len(pts), dtype=bool)
        return res[0] if single else res

    # For a CCW convex polygon, p is inside iff cross(edge, p - v_i) >= -eps for all edges
    n_verts = len(poly)
    inside = np.ones(len(pts), dtype=bool)
    for i in range(n_verts):
        v0 = poly[i]
        v1 = poly[(i + 1) % n_verts]
        edge = v1 - v0
        rel = pts - v0
        cross = edge[0] * rel[:, 1] - edge[1] * rel[:, 0]
        inside &= cross >= -eps
    return bool(inside[0]) if single else inside


def polygon_is_trapezoidal_not_axis_rect(poly: np.ndarray, *, tol: float = 1e-2) -> bool:
    """Diagnostic check verifying a 4-vertex unclipped frustum is genuinely projective (not a rectangle)."""
    poly = np.asarray(poly, dtype=np.float64)
    if len(poly) != 4:
        return True
    # Compare top edge length vs bottom edge length (opposite edges differ under perspective)
    d0 = float(np.linalg.norm(poly[1] - poly[0]))
    d2 = float(np.linalg.norm(poly[3] - poly[2]))
    d1 = float(np.linalg.norm(poly[2] - poly[1]))
    d3 = float(np.linalg.norm(poly[0] - poly[3]))
    return abs(d0 - d2) > tol or abs(d1 - d3) > tol
