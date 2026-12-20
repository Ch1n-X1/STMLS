"""Method parameters and numerical settings for reconstruction."""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping
import math

from . import _defaults as defaults


@dataclass(frozen=True)
class CompatibilityOptions:
    """Choose the anchor search width and validate the reconstruction settings."""

    anchor_candidate_neighbors: int = 48
    side_quota_rule: str = "depth_density"
    spectral_accumulation_dtype: str = "float32"

    def __post_init__(self):
        if (
            not isinstance(self.anchor_candidate_neighbors, int)
            or isinstance(self.anchor_candidate_neighbors, bool)
            or self.anchor_candidate_neighbors < 1
        ):
            raise ValueError("anchor_candidate_neighbors must be a positive integer")
        if self.side_quota_rule != "depth_density":
            raise ValueError("STMLS allocates points by depth and section size (depth_density)")
        if self.spectral_accumulation_dtype != "float32":
            raise ValueError("Expression decoding requires float32 accumulation")


@dataclass(frozen=True)
class MethodConfig:
    """Method parameters and task controls. CV selects eta_0, gamma, alpha and pi.

    d_g controls anchor matching. The d_1 representation supplies expression
    and classifier features. A nonzero alpha also uses the d_2 representation.
    """

    d_g: int = 50
    k_context: int = 20
    omega_c: float = 0.7
    k_m: int = 36
    k_retrieval: int = 32
    alpha: float = 1.0
    pi: float = 0.5
    eta_0: float = 0.25
    gamma: float = 0.5
    d_1: int = 64
    d_2: int = 256
    planar: bool = False
    depth_refinement: bool = False
    compatibility: CompatibilityOptions = CompatibilityOptions()

    def __post_init__(self):
        for name in ("d_g", "k_context", "k_m", "k_retrieval", "d_1", "d_2"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.d_2 <= self.d_1:
            raise ValueError("d_2 must be greater than d_1")
        if self.k_retrieval < 2:
            raise ValueError("k_retrieval must allow at least two donors")
        for name in ("omega_c", "alpha", "pi", "eta_0", "gamma"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and lie in [0, 1]")
        if self.eta_0 > 0.5:
            raise ValueError("eta_0 must not exceed 0.5")
        if not isinstance(self.planar, bool) or not isinstance(
            self.depth_refinement, bool
        ):
            raise ValueError("planar and depth_refinement must be booleans")
        if isinstance(self.compatibility, Mapping):
            object.__setattr__(
                self, "compatibility", CompatibilityOptions(**self.compatibility)
            )
        if not isinstance(self.compatibility, CompatibilityOptions):
            raise TypeError("compatibility must be CompatibilityOptions")

    @classmethod
    def from_candidate(cls, candidate: Mapping[str, Any], base=None):
        """Apply a cross-validation candidate to a base configuration."""
        base = cls() if base is None else base
        if not isinstance(base, cls):
            raise TypeError("base must be MethodConfig")
        fixed = {
            "active": defaults.ACTIVE_DONORS,
            "raw_blend": 0.0,
            "bandwidth": defaults.EXPRESSION_BANDWIDTH,
            "feature_mode": "svd",
        }
        for name, expected in fixed.items():
            if name in candidate and candidate[name] != expected:
                raise ValueError(f"{name} must equal {expected!r}")
        aliases = {
            "geometry_dimension": "d_g",
            "context_k": "k_context",
            "omega_context": "omega_c",
            "mls_k": "k_m",
            "retrieval": "k_retrieval",
            "alpha": "alpha",
            "final_class_blend": "pi",
            "boundary_base": "eta_0",
            "consensus_strength": "gamma",
        }
        unknown = (
            set(candidate) - set(aliases) - set(fixed) - {"id", "stage", "geometry_id"}
        )
        if unknown:
            raise ValueError(f"Unsupported CV candidate fields: {sorted(unknown)}")
        updates = {
            target: candidate[source]
            for source, target in aliases.items()
            if source in candidate
        }
        return replace(base, **updates)

    def to_candidate(self):
        return {
            "geometry_dimension": self.d_g,
            "context_k": self.k_context,
            "omega_context": self.omega_c,
            "mls_k": self.k_m,
            "retrieval": self.k_retrieval,
            "alpha": self.alpha,
            "final_class_blend": self.pi,
            "boundary_base": self.eta_0,
            "consensus_strength": self.gamma,
            "active": defaults.ACTIVE_DONORS,
            "raw_blend": 0.0,
            "bandwidth": defaults.EXPRESSION_BANDWIDTH,
            "feature_mode": "svd",
        }

    def to_dict(self):
        return asdict(self)

    def native_method(self, runtime=None):
        """Translate model and runtime options into reconstruction settings."""
        point_limit = float(
            getattr(runtime, "solver_time_limit_seconds", defaults.POINT_TIME_LIMIT_SECONDS)
        )
        return {
            "geometry_dimension": self.d_g,
            "context_k": self.k_context,
            "context_neighborhood_mode": "fixed_k",
            "context_label_mode": "hard",
            "boundary_k": 20,
            "candidate_edge_k": self.compatibility.anchor_candidate_neighbors,
            "mls_k": self.k_m,
            "donor_k": self.k_retrieval,
            "planar": self.planar,
            "anchor_mode": "single_threshold",
            "landmark_margin_threshold_high": 0.1,
            "mls_implementation": "fast",
            "runtime": {
                name: int(getattr(runtime, name, default))
                for name, default in (
                    ("mls_batch", 2048),
                    ("candidate_rows", 8192),
                    ("diagnostic_rows", 1024),
                    ("inference_batch", 2048),
                )
            },
            "seeds": {
                "representation_and_field": defaults.REPRESENTATION_SEED,
                "class_head": defaults.CLASS_HEAD_SEED,
            },
            "representation": {
                "class_dimension": self.d_1,
                "expression_dimension": self.d_2,
                "algorithm": "randomized",
                "n_iter": 5,
                "n_oversamples": 10,
                "power_iteration_normalizer": "auto",
                "tol": 0.0,
                "decode_floor": 0.0,
                "latent_scaling": {
                    "default": "standard",
                    "geometry": None,
                    "low_expression": None,
                    "high_expression": None,
                },
            },
            "anchor": {
                "coordinate_quantile": 0.9,
                "coordinate_reference_mode": "nearest_d1",
                "expression_quantile": 0.5,
                "context_quantile": 0.5,
                "gate_coordinate": True,
                "gate_expression": True,
                "gate_context": True,
                "cost_scale_mode": "gate_threshold",
                "clip_coordinate_cost": False,
                "clip_expression_cost": False,
                "clip_context_cost": False,
                "clip_boundary_cost": False,
                "weights_CXEB": [0.0, self.omega_c, 1.0 - self.omega_c, 0.0],
                "enabled_costs_CXEB": [False, True, True, False],
                "renormalize_enabled_costs": True,
                "landmark_margin_weight": True,
                "landmark_margin_confidence_scale": 0.5,
                "singleton_second_gap": 2.0,
                "region_top_k": 2,
            },
            "deformation": {
                "ridge": 1.0e-4,
                "region_penalty": True,
                "displacement_envelope": True,
                "affine_slope": True,
                "region_layer": True,
                "inplane_convergence_relaxation": self.eta_0,
                "boundary_adaptive_relaxation": True,
                "boundary_relaxation_maximum": 1.0,
                "boundary_relaxation_quantile": 0.9,
                "boundary_relaxation_power": 1.0,
                "boundary_relaxation_neighbors": 20,
            },
            "point_generation": {
                "time_limit_seconds": point_limit,
                "side_quota_mode": self.compatibility.side_quota_rule,
            },
            "consensus": {
                "enabled": True,
                "mode": "cross_flank_envelope_mls",
                "strength": self.gamma,
                "neighbors": 36,
                "minimum_anchor_pairs": 8,
                "ridge": 1.0e-4,
                "use_region_prior": True,
                "region_prior_strength": 1.0,
                "bounded_projection": True,
                "affine_slope": True,
                "batch_size": 2048,
                "same_label": True,
                "activation_quantile": 0.9,
                "bandwidth_spacing": 1.5,
                "support_radius_spacing": 2.0,
                "support_power": 1.0,
                "movement_cap_spacing": 1.0,
            },
            "surface_mls": {
                "enabled": self.depth_refinement,
                "neighbors": 36,
                "bandwidth_scale": 1.0,
                "strength": 1.0,
                "mean_calibration": True,
                "batch_size": 8192,
            },
            "joint": {"spectral_alpha": self.alpha, "final_class_blend": self.pi},
        }
