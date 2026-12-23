from collections.abc import Sequence

import scipy.optimize as scipy_optimize  # type: ignore
from mujoco.sysid._src import model_modifier as model_modifier
from mujoco.sysid._src import parameter as parameter
from mujoco.sysid._src.optimize import calculate_intervals as calculate_intervals
from mujoco.sysid._src.residual import BuildModelFn as BuildModelFn
from mujoco.sysid._src.trajectory import ModelSequences as ModelSequences
from mujoco.sysid.report.builder import ReportBuilder as ReportBuilder
from mujoco.sysid.report.sections.covariance import Covariance as Covariance
from mujoco.sysid.report.sections.optimization_trace import (
    OptimizationTrace as OptimizationTrace,
)
from mujoco.sysid.report.sections.parameters import ParametersTable as ParametersTable
from mujoco.sysid.report.sections.signals import SignalReport as SignalReport

def default_report(
    models_sequences: Sequence[ModelSequences],
    initial_params: parameter.ParameterDict,
    opt_params: parameter.ParameterDict,
    residual_fn,
    opt_result: scipy_optimize.OptimizeResult,
    title: str = "SysID",
    save_path=None,
    build_model: BuildModelFn | None = ...,
    generate_videos: bool = True,
) -> ReportBuilder:
    """Returns a ReportBuilder containing experiment results.

    Users needing a custom report can copy and modify this code.
    """
