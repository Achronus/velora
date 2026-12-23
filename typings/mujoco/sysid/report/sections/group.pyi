from typing import Any

from _typeshed import Incomplete
from mujoco.sysid.report.sections.base import ReportSection as ReportSection

class GroupSection(ReportSection):
    """A report section that groups multiple other sections together."""

    sections: Incomplete
    def __init__(
        self,
        title: str,
        sections: list[ReportSection],
        anchor: str = "",
        collapsible: bool = True,
    ) -> None: ...
    @property
    def title(self) -> str: ...
    @property
    def anchor(self) -> str: ...
    @property
    def template_filename(self) -> str: ...
    def header_includes(self) -> set[str]: ...
    def get_context(self) -> dict[str, Any]: ...
