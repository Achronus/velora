from typing import Any

import numpy as np
from mujoco.sysid._src import parameter as parameter
from mujoco.sysid.report.sections.base import ReportSection as ReportSection
from mujoco.sysid.report.utils import plotly_script_tag as plotly_script_tag

class ParameterDistribution(ReportSection):
    """Displays the identified parameters relative to their bounds and nominal values.

    Visualization: One horizontal track per parameter with markers for Nominal,
    Identified, and Bounds.
    """
    def __init__(
        self,
        title: str,
        opt_params: parameter.ParameterDict,
        initial_params: parameter.ParameterDict,
        confidence_intervals: np.ndarray | None = None,
        height_per_param: int = 60,
        anchor: str = "",
        collapsible: bool = True,
    ) -> None: ...
    @property
    def template_filename(self) -> str: ...
    @property
    def title(self) -> str: ...
    @property
    def anchor(self) -> str: ...
    def header_includes(self) -> set[str]: ...
    def get_context(self) -> dict[str, Any]: ...
