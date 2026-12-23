from collections.abc import Sequence
from typing import Any

import numpy as np
from mujoco.sysid.report.sections.base import ReportSection as ReportSection
from mujoco.sysid.report.utils import plotly_script_tag as plotly_script_tag
from numpy import typing as npt

class OptimizationTrace(ReportSection):
    """Displays plots summarizing the optimization process."""
    def __init__(
        self,
        title: str,
        objective: Sequence[float],
        candidate: Sequence[npt.ArrayLike],
        bounds: tuple[Sequence[float] | np.ndarray, Sequence[float] | np.ndarray]
        | None = None,
        param_names: Sequence[str] | None = None,
        log_diff: bool = True,
        bound_eps: float = 0.001,
        dims_per_page: int = 6,
        anchor: str = "",
        collapsible: bool = True,
    ) -> None: ...
    @property
    def template_filename(self) -> str: ...
    @property
    def title(self) -> str: ...
    @property
    def anchor(self) -> str: ...
    def header_sections(self) -> set[str]: ...
    def get_context(self) -> dict[str, Any]: ...
