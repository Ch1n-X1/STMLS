"""STMLS reconstructs virtual spatial transcriptomic sections."""
from .config import MethodConfig, CompatibilityOptions
from .inputs import SliceData, Query
from .progress import show_progress
from .api import FittedPair, FitCache, Prediction, fit_pair, predict, tune_sources
from .runtime import RuntimeConfig, PairJob, QueryJob, run_pair_jobs
from .workflow import cross_validate

__version__ = "0.2.0"
__all__ = [
    "MethodConfig",
    "CompatibilityOptions",
    "RuntimeConfig",
    "SliceData",
    "Query",
    "FittedPair",
    "FitCache",
    "Prediction",
    "fit_pair",
    "predict",
    "show_progress",
    "tune_sources",
    "PairJob",
    "QueryJob",
    "run_pair_jobs",
    "cross_validate",
]
