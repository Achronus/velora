import abc
from collections.abc import Iterable
from typing import Any

class ReportSection(abc.ABC, metaclass=abc.ABCMeta):
    """Abstract base class for all report sections."""
    @property
    @abc.abstractmethod
    def template_filename(self) -> str:
        """The filename of the Jinja2 template (e.g., 'parameters.html')."""
    @abc.abstractmethod
    def get_context(self) -> dict[str, Any]:
        """Returns data needed by the template."""
    def __init__(self, collapsible: bool = True, is_open: bool = True) -> None: ...
    @property
    def title(self) -> str: ...
    @property
    def anchor(self) -> str:
        """Returns a unique HTML anchor string."""
    @property
    def collapsible(self) -> bool: ...
    @property
    def is_open(self) -> bool: ...
    def header_includes(self) -> Iterable[str]:
        """Returns strings (like <script> tags) to add to <head>."""
