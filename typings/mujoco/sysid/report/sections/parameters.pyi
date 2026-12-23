from typing import Any

from mujoco.sysid._src import parameter as parameter
from mujoco.sysid.report.sections.base import ReportSection as ReportSection

class ParametersTable(ReportSection):
    """Displays a table of identified, initial, and nominal parameters."""
    def __init__(
        self,
        title: str,
        opt_params: parameter.ParameterDict,
        initial_params: parameter.ParameterDict,
        anchor: str = "",
        collapsible: bool = True,
    ) -> None: ...
    @property
    def title(self) -> str: ...
    @property
    def anchor(self) -> str: ...
    @property
    def template_filename(self) -> str:
        """Tells the builder to look for 'parameters_table.html'."""
    def header_includes(self) -> set[str]: ...
    def get_context(self) -> dict[str, Any]: ...
