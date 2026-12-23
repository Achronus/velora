from typing import Any

from _typeshed import Incomplete
from mujoco.sysid.report.sections.base import ReportSection as ReportSection

class RowSection(ReportSection):
    """A report section that displays multiple other sections side-by-side."""

    sections: Incomplete
    def __init__(
        self,
        title: str,
        sections: list[ReportSection],
        anchor: str = "",
        collapsible: bool = True,
        description: str = "",
    ) -> None: ...
    @property
    def title(self) -> str: ...
    @property
    def anchor(self) -> str: ...
    @property
    def template_filename(self) -> str: ...
    def header_includes(self) -> set[str]: ...
    def get_context(self) -> dict[str, Any]: ...
