"""Uniform prediction and uncertainty output contract for GoalX Week 2 causal baselines."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CausalProvenance:
    """Explicit record of which past observations informed a prediction (always <= target time)."""

    obs_count_used: int
    first_obs_frame_id: int | None
    last_obs_frame_id: int | None
    last_obs_timestamp_s: float | None


@dataclass
class PredictionRecord:
    """Standardized causal prediction record with explicit uncertainty and provenance."""

    match_id: str
    period: int
    frame_id: int
    timestamp_s: float
    entity_id: str
    horizon_s: float
    evidence_age_s: float | None
    visibility_category: str
    method_id: str
    config_id: str
    abstained: bool
    mean_xy: np.ndarray | None
    cov_xy: np.ndarray | None
    samples_xy: np.ndarray | None
    sample_weights: np.ndarray | None
    provenance: CausalProvenance
    existence_assumed: bool = True
    uses_oracle_visibility_category: bool = False
    distribution_type: str = "gaussian"  # "none", "gaussian", "weighted_particles", "abstained_infeasible_complement"
    support_margin_m: float | None = None
    abstention_reason: str | None = None

    def validate(self) -> None:
        if self.provenance.last_obs_timestamp_s is not None:
            if self.provenance.last_obs_timestamp_s > self.timestamp_s + 1e-9:
                raise ValueError(
                    f"Causal violation: last_obs_timestamp_s={self.provenance.last_obs_timestamp_s} "
                    f"> timestamp_s={self.timestamp_s}"
                )
        if not self.abstained:
            if self.mean_xy is None or self.cov_xy is None:
                raise ValueError("Non-abstained prediction must supply mean_xy and cov_xy")
            if self.mean_xy.shape != (2,) or not np.all(np.isfinite(self.mean_xy)):
                raise ValueError("mean_xy must be a finite (2,) array")
            if self.cov_xy.shape != (2, 2) or not np.all(np.isfinite(self.cov_xy)):
                raise ValueError("cov_xy must be a finite (2, 2) array")
            eigvals = np.linalg.eigvalsh(0.5 * (self.cov_xy + self.cov_xy.T))
            if float(np.min(eigvals)) < -1e-9:
                raise ValueError(f"cov_xy is not positive semidefinite (min eig={np.min(eigvals):.3e})")
            if self.samples_xy is not None:
                if self.samples_xy.ndim != 2 or self.samples_xy.shape[1] != 2 or not np.all(np.isfinite(self.samples_xy)):
                    raise ValueError("samples_xy must be finite (M, 2)")
                if self.sample_weights is None or len(self.sample_weights) != len(self.samples_xy):
                    raise ValueError("sample_weights must match samples_xy length")
                if not np.all(np.isfinite(self.sample_weights)) or np.any(self.sample_weights < 0):
                    raise ValueError("sample_weights must be finite and non-negative")
                if abs(float(np.sum(self.sample_weights)) - 1.0) > 1e-5:
                    raise ValueError("sample_weights must sum to 1.0")
