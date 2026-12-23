import abc
import contextlib
import dataclasses
import logging
from typing import Any

import mujoco
from mujoco.studio import batch as _batch
from mujoco.studio import batch as batch
from mujoco.studio import endpoints as endpoints
from mujoco.studio import hot_reload as hot_reload
from mujoco.studio import messages as messages
from mujoco.studio import plugin_registry
from mujoco.studio import plugin_registry as plugin_registry
from mujoco.studio import ux as ux
from mujoco.studio.web import client_camera as client_camera

logger: logging.Logger

@dataclasses.dataclass(frozen=True)
class _HostedGuiSubmission:
    """One plugin's queued hosted-GUI submission for the current frame."""

    gui: messages.HostedGui
    build_gui: messages.BuildGuiFn
    owner: Any

GFX_MODES: tuple[str, ...]

@dataclasses.dataclass
class ViewerConfig:
    """Common configuration for creating a viewer window."""

    title: str = ...
    width: int = ...
    height: int = ...
    gfx: str = ...
    http_port: int = ...
    private: bool = ...
    open_browser: bool = ...
    max_spectators: int = ...
    hot_reload: str = ...

@dataclasses.dataclass(frozen=True)
class ViewerInitEvent(messages.Event):
    """Lifecycle event dispatched locally once when a ``Viewer`` initializes.

    ``plugin.ViewerPlugin`` caches ``event.viewer`` as ``self.viewer`` above
    ``CRITICAL`` priority, so ``self.viewer`` is already set when subclass
    handlers run.
    """

    viewer: Viewer

@dataclasses.dataclass(frozen=True)
class ThemeEvent(messages.Event):
    """Dispatched on the viewer when the host changes the UI theme."""

    theme: ux.GuiTheme

class Viewer(abc.ABC, metaclass=abc.ABCMeta):
    """Base class for any viewer.

    Owns the communication endpoint, plugin registry and core visualization
    objects. The application is rendered by calling ``sync()``.
    """

    config: ViewerConfig
    exit_reason: str
    model: mujoco.MjModel
    data: mujoco.MjData
    model_path: str
    show_status_bar: bool
    camera: mujoco.MjvCamera
    cam_speed: float
    client_camera: client_camera.ClientCameraSync | None
    camera_index: int
    perturb: mujoco.MjvPerturb
    vis_options: mujoco.MjvOption
    extra_geoms: list[mujoco.MjvGeom]
    batch: _batch.Batch
    render_flags: ux.RenderFlags
    plugins: plugin_registry.PluginRegistry
    def __init__(
        self,
        config: ViewerConfig,
        endpoint: endpoints.ViewerEndpoint,
        *,
        model: mujoco.MjModel | None = None,
        plugins: list[Any] | None = None,
        camera: mujoco.MjvCamera | None = None,
        vis_options: mujoco.MjvOption | None = None,
        perturb: mujoco.MjvPerturb | None = None,
        render_flags: ux.RenderFlags | None = None,
        extra_geoms: list[mujoco.MjvGeom] | None = None,
    ) -> None:
        """Initializes the Viewer.

        Args:
          config: Viewer window configuration.
          endpoint: The viewer endpoint for communication with the sim side.
          model: Optional initial MjModel. If None, an empty model is created from
            an empty MjSpec. The Viewer deep-copies this model and creates its own
            MjData.
          plugins: Optional list of plugin instances for viewer-side processing.
          camera: Camera parameters. Internal object is created if None.
          vis_options: Visualization options. Internal object is created if None.
          perturb: Perturbation parameters. Internal object is created if None.
          render_flags: Render flags. Internal object is created if None.
          extra_geoms: List of extra geoms. Internal list is created if None.
        """
    def close(self) -> None:
        """Closes the viewer, sends an exit event and shuts down the endpoint."""
    def is_running(self) -> bool:
        """Returns True while the viewer has not been closed."""
    def send_to_sim(self, message: messages.Message) -> None:
        """Sends a message to the simulation process."""
    def send_if_changes(
        self, *make_messages: messages.MakeMessage
    ) -> contextlib.AbstractContextManager[None]:
        """Sends the messages that change during the ``with`` block to the sim.

        Calls each ``make_message()`` on entering and on leaving the block and
        sends those that differ. Nothing is sent if the viewer stops running or
        its model is replaced during the block.
        """
    def get_sim_events(self) -> list[messages.Event]:
        """Returns all pending events from the simulation."""
    def get_sim_snapshots(self) -> list[messages.Snapshot]:
        """Returns all pending latest snapshots from the simulation, one per type."""
    def dispatch(self, message: messages.Message) -> None:
        """Dispatches a message to registered handlers in priority order."""
    @property
    def gui_host(self) -> Any:
        """The designated top-level host plugin for this viewer, or None."""
    @gui_host.setter
    def gui_host(self, host: Any) -> None:
        """Registers the single designated host plugin for this viewer.

        Only a top-level application plugin that owns global chrome (theme,
        dockspace, menu bar) and catch-all `HostGuiEvent` hosting should set
        `self.viewer.gui_host = self` during `ViewerInitEvent` at
        `Priority.CRITICAL`. Cooperating plugins that only host their own sibling
        panels must not claim `gui_host`.

        Args:
          host: The designated host plugin instance, or `None` to clear it. Setting
            the same instance again is a no-op.

        Raises:
          RuntimeError: If a different plugin is already registered as `gui_host`.
        """
    @property
    def hosted_guis(self) -> tuple[messages.HostedGui, ...]:
        """Hosted GUIs submitted on the latest frame, in submission order."""
    def hosted_gui(self, name_or_id: str) -> messages.HostedGui | None:
        """Finds an active `HostedGui` by exact name or `###id`."""
    def hosted_gui_owner(self, gui: messages.HostedGui) -> Any | None:
        """Returns the registered `ViewerPlugin` that owns `gui`, or None."""
    def build_hosted_gui(self, gui: messages.HostedGui) -> None:
        """Builds a submitted hosted GUI during the active `HostGuiEvent`.

        Cooperating plugins whose own hosted GUI callback renders claimed child
        panels can call `self.viewer.build_hosted_gui(child)` without storing the
        `HostGuiEvent` instance across frames.

        Args:
          gui: A `HostedGui` entry submitted on the current frame.

        Raises:
          RuntimeError: If called outside `HostGuiEvent`.
        """
    def submit_hosted_gui(
        self,
        name: str,
        build_gui: messages.BuildGuiFn,
        *,
        default_open: bool = True,
        description: str = "",
        shape_hint: messages.GuiShapeHint | None = None,
        owner: Any = None,
    ) -> messages.HostedGui:
        """Queues an app-hosted GUI to be built during this frame's `HostGuiEvent`.

        Creates a `HostedGui` the first time a given ID (the suffix after `###`, or
        `name` itself) is submitted, reuses that entry (preserving `open`) if the ID
        is submitted again after missing a frame, refreshes `name`, `description`,
        and `shape_hint` on subsequent frames, and queues `build_gui` to be invoked
        by a cooperating plugin or the designated application host during
        `HostGuiEvent` (or by the viewer's fallback floating window if unclaimed).

        Args:
          name: Dear ImGui label/ID string.
          build_gui: Zero-argument callable that submits the hosted GUI's interior
            widgets.
          default_open: Initial `HostedGui.open` value the first time this ID is
            submitted.
          description: Optional short description shown by hosts in tooltips,
            headers, or menus.
          shape_hint: Optional advisory shape hint (`GuiShapeHint.TALL`, `WIDE`, or
            `SQUARE`), or `None` to use the host's default placement.
          owner: Optional plugin instance recorded as the owner for this frame.

        Returns:
          The live `HostedGui` entry for this ID, so the caller can read or set
          `open` on the same frame. A duplicate submission returns the entry of
          the first one.

        Raises:
          RuntimeError: If called outside `BuildGuiEvent` (including recursively
            from inside a hosted GUI callback).
          ValueError: If `name` is empty, contains a NUL byte, or has an empty ID
            after `###`.
        """
    def dispatch_gui(self) -> None:
        """Runs one GUI frame: collect submissions, host them, draw fallbacks."""
    @property
    def status_bar_window(self) -> tuple[float, float, float, float] | None:
        """Browser-provided ``(x, y, w, h)`` rect for StatusBar, or None natively."""
    def load_model(self, model: mujoco.MjModel, model_path: str = "") -> None:
        """Deep-copies a model and creates fresh data for the viewer."""
    @abc.abstractmethod
    def prepare_next_frame(self) -> bool:
        """Advances to the next frame; returns whether one is ready to render."""
    @abc.abstractmethod
    def sync(self) -> None:
        """Renders the scene using the viewer's current model and data."""
    def sync_idle(self) -> None:
        """Updates viewer state when prepare_next_frame() returned False."""
    @abc.abstractmethod
    def get_drop_file(self) -> str: ...
    @abc.abstractmethod
    def upload_image(
        self, tex_id: int, img: str | bytes, width: int, height: int, bpp: int
    ) -> int: ...

def run_viewer_loop(viewer: Viewer) -> None:
    """Minimal viewer loop: process sim messages, dispatch lifecycle events, sync.

    Runs until the viewer window is closed or an exit event is received.
    On exit, closes the viewer (which sends an ExitEvent to the sim side). The
    viewer is closed even if a plugin handler raises, so its resources are
    released on this thread and the sim side is told to exit before the
    exception propagates.

    An unhandled exception is also logged here, on the viewer thread, as soon as
    it happens: the sim side only re-raises it the next time it touches the
    handle, which may be much later or never (e.g. a notebook cell that has
    already returned).

    Args:
      viewer: A Viewer that owns the endpoint and plugin registry.
    """
