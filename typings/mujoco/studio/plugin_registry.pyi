from typing import Any, Callable, NamedTuple

from mujoco.studio import messages as messages

Handler = Callable[..., Any]
HandlerWrapper = Callable[[Any, Handler], Handler]
CallbackWrapper = Callable[[Any, Callable[[], None], str], Callable[[], None]]

class HandledPluginError(Exception):
    """Raised after a wrapped deferred callback already logged its exception."""

class PrioritizedHandler(NamedTuple):
    """A registered handler and its priority; higher priorities run first."""

    priority: int
    handler: Handler

class PluginRegistry:
    """Runtime registry of discovered handlers from plugin instances.

    The set of plugins is fixed at construction: there is no late registration.
    ``hot_reload`` relies on this — it scans ``plugins`` once per registry, and a
    reload swaps the class of an existing instance and calls ``rebuild_handlers``,
    but never adds an instance. Plugins therefore need to be registered up front;
    see the hot-reload design goal in ``hot_reload.py``.
    """

    plugins: list[Any]
    handlers: dict[Any, list[PrioritizedHandler]]
    def __init__(self, plugins: list[Any] | None = None) -> None: ...
    def rebuild_handlers(
        self,
        wrap: HandlerWrapper | None = None,
        *,
        wrap_callback: CallbackWrapper | None = None,
    ) -> None:
        """Discovers and registers handlers for all plugins in ``self.plugins``.

        Args:
          wrap: Optional ``wrap(plugin, handler)`` returning the callable to
            register in place of ``handler`` (e.g. to log its exceptions).
          wrap_callback: Optional ``wrap_callback(plugin, fn, name)`` wrapping
            deferred callbacks (such as hosted-GUI builders) owned by a plugin.
        """
    def wrap_callback(
        self, plugin: Any, fn: Callable[[], None], name: str
    ) -> Callable[[], None]:
        """Wraps a plugin's deferred callback if a callback wrapper is installed."""
    def dispatch(
        self, message: Any, *, on_handled_error: Callable[[], None] | None = None
    ) -> None:
        """Dispatches a message to registered handlers in priority order.

        Args:
          message: The message instance to dispatch.
          on_handled_error: Optional zero-argument recovery callback invoked if a
            handler raises `HandledPluginError`. When provided, each failing
            handler is isolated so remaining handlers still run; when `None`,
            `HandledPluginError` propagates to the caller.
        """
