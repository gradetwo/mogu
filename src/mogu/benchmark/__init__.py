"""Benchmarking: golden sets and operational diagnostic metrics."""

from .golden import load_golden_set, run_golden_benchmark
from .metrics import compute_pipeline_diagnostics

__all__ = ["compute_pipeline_diagnostics", "load_golden_set", "run_golden_benchmark"]
