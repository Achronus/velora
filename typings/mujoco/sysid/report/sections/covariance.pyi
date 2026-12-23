from collections.abc import Callable as Callable
from typing import Any

from mujoco.sysid._src import parameter as parameter
from mujoco.sysid.report.sections.base import ReportSection as ReportSection
from mujoco.sysid.report.utils import get_text_color as get_text_color
from numpy import typing as npt

class Covariance(ReportSection):
    """Displays values of the covariance and correlation matrices.

    Assumed to be symmetric.
    """
    def __init__(
        self,
        title: str,
        covariance: npt.ArrayLike,
        parameter_dict: parameter.ParameterDict,
        anchor: str = "",
        collapsible: bool = True,
    ) -> None: ...
    @property
    def template_filename(self) -> str: ...
    @property
    def title(self): ...
    @property
    def anchor(self) -> str: ...
    def get_context(self) -> dict[str, Any]: ...
    def header_includes(self) -> set[str]: ...
