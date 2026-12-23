from typing import Any

from mujoco.sysid._src import parameter as parameter
from mujoco.sysid.report.sections.base import ReportSection as ReportSection

class AutomatedInsights(ReportSection):
    """Analyzes identification results and generates automated insights/suggestions.

    Currently checks for parameters stuck at boundaries.
    """
    def __init__(
        self,
        title: str,
        parameter_dict: parameter.ParameterDict,
        anchor: str = "insights",
        collapsible: bool = True,
    ) -> None: ...
    @property
    def template_filename(self) -> str: ...
    @property
    def title(self) -> str: ...
    @property
    def anchor(self) -> str: ...
    def get_context(self) -> dict[str, Any]: ...
