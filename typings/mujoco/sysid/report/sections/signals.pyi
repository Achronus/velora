from typing import Any

import mujoco
from mujoco.sysid._src import timeseries as timeseries
from mujoco.sysid.report.sections.base import ReportSection as ReportSection
from mujoco.sysid.report.utils import plotly_script_tag as plotly_script_tag

class SignalReport(ReportSection):
    """A report section comparing predicted vs measured observation data."""
    def __init__(
        self,
        title: str,
        model: mujoco.MjModel,
        size_factor: float = 1.0,
        title_prefix: str = "",
        max_datapoints: int | None = 300,
        resample_to_frequency: float | None = None,
        anchor: str = "",
        ts_dict=None,
        collapsible: bool = True,
    ) -> None: ...
    @property
    def title(self) -> str: ...
    @property
    def anchor(self) -> str: ...
    @property
    def template_filename(self) -> str:
        """Tells the builder to look for 'sensors.html'."""
    def header_includes(self) -> set[str]:
        """Ensures the Plotly Javascript library is loaded in <head>."""
    def get_context(self) -> dict[str, Any]: ...
