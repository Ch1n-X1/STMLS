"""Batch prediction and resource management for STMLS."""
from .config import RuntimeConfig, WorkerContext, PairJob, QueryJob, PredictionBundle
from .clock import ComputeClock
from .resources import ResourcePlan, plan_resources

__all__ = [
    "RuntimeConfig",
    "WorkerContext",
    "PairJob",
    "QueryJob",
    "PredictionBundle",
    "ComputeClock",
    "ResourcePlan",
    "plan_resources",
    "run_pair_jobs",
]


def run_pair_jobs(*args, **kwargs):
    """Run pair jobs with the STMLS engine or a custom engine factory."""
    from .executor import run_pair_jobs as run

    return run(*args, **kwargs)
