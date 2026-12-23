from typing import Any

from _typeshed import Incomplete
from mujoco.sysid.report.sections.base import ReportSection as ReportSection

TEMPLATE_DIR: Incomplete

class ReportBuilder:
    """Assembles report sections into a complete HTML report."""
    def __init__(
        self, title: str, global_context: dict[str, Any] | None = None
    ) -> None: ...
    def add_section(self, section: ReportSection) -> None: ...
    def build(self) -> str:
        """Render all sections into a complete HTML report string."""
    def save(self, path: str) -> None: ...
