"""
Experiment management package for Topology-aware-FDL.
"""
from src.experiments.builder import TopologyEngineFactory, detect_device, check_invariants
from src.experiments.runner import ExperimentRunner, SingleExperimentRunner
from src.experiments.visualizer import (
    plot_experiment_results,
    plot_comparison_convergence,
    plot_robustness_summary,
    plot_byzantine_matrix,
)


def __getattr__(name: str):
    if name in ("V5ExperimentVisualizer", "generate_v5_visualizations"):
        from src.experiments import v5_visualizer
        return getattr(v5_visualizer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "TopologyEngineFactory",
    "detect_device",
    "check_invariants",
    "ExperimentRunner",
    "SingleExperimentRunner",
    "plot_experiment_results",
    "plot_comparison_convergence",
    "plot_robustness_summary",
    "plot_byzantine_matrix",
    "V5ExperimentVisualizer",
    "generate_v5_visualizations",
]
